# SPDX-License-Identifier: Apache-2.0
# Adapted from in-hand-rotation-mjlab, commit 0ab03eb2244b4a1a020d94ef38a4823bb9e15ba0.
# See NOTICE for source paths and modifications.
from __future__ import annotations

from pathlib import Path
from contextlib import nullcontext
import json

from typing import TYPE_CHECKING


import numpy as np

import torch

from mjlab.entity import Entity

from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab.managers.event_manager import requires_model_fields

from mjlab.utils.lab_api.math import (
    quat_from_euler_xyz,
    quat_mul,
    sample_uniform,
)

from pod.mdp.events import _resolve_env_ids, _resolve_geom_ids

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_CUBE_CFG = SceneEntityCfg("cube", geom_names=("cube_geom",))


def _load_grasp_cache(
    env: ManagerBasedRlEnv,
    cache_file: str,
) -> dict[str, torch.Tensor] | None:
    cache_path = str(Path(cache_file).expanduser())
    cached_path = getattr(env, "_hand_cube_grasp_cache_path", None)
    cached_obj = getattr(env, "_hand_cube_grasp_cache", None)
    if cached_obj is not None and cached_path == cache_path:
        return cached_obj

    if not Path(cache_path).is_file():
        raise FileNotFoundError(f"Grasp cache is required: {cache_path}")

    if Path(cache_path).suffix == ".json":
        initial = json.loads(Path(cache_path).read_text())["preview_state"]
        source = nullcontext({key: np.asarray(value) for key, value in initial.items()})
    else:
        source = np.load(cache_path, allow_pickle=False)
    with source as data:
        size_key = next(
            (
                k
                for k in (
                    "cube_size",
                    "cube_half_size",
                    "cube_size_half",
                    "size",
                    "sizes",
                )
                if k in data
            ),
            None,
        )
        if size_key is None:
            raise ValueError(
                f"Grasp cache '{cache_path}' missing cube size key. "
                "Expected one of: cube_size/cube_half_size/size/sizes."
            )

        if "cube_pose_rel" in data:
            cube_pose_rel = data["cube_pose_rel"]
        elif "cube_pose" in data:
            cube_pose_rel = data["cube_pose"]
        elif "cube_pos_rel" in data and "cube_quat" in data:
            cube_pose_rel = np.concatenate([data["cube_pos_rel"], data["cube_quat"]], axis=-1)
        else:
            raise ValueError(
                f"Grasp cache '{cache_path}' missing cube pose key. "
                "Expected cube_pose_rel or cube_pose (Nx7)."
            )

        sizes = np.asarray(data[size_key], dtype=np.float32).reshape(-1)
        cube_pose_rel = np.asarray(cube_pose_rel, dtype=np.float32)
        # B2_v4 全状态恢复协议（GUIDE 5.7）：关节角/速度与命令目标（来源方案缓存没有这些键）
        extra = {
            key: np.asarray(data[key], dtype=np.float32)
            for key in ("joint_pos", "joint_vel", "cmd_targets")
            if key in data
        }

    if cube_pose_rel.ndim != 2 or cube_pose_rel.shape[1] != 7:
        raise ValueError(f"cube pose must be shape (N, 7), got {cube_pose_rel.shape}")
    n = sizes.shape[0]
    if cube_pose_rel.shape[0] != n:
        raise ValueError(
            "Grasp cache arrays must have same first dimension: "
            f"sizes={sizes.shape}, cube_pose={cube_pose_rel.shape}"
        )

    cache = {
        "cube_size": torch.from_numpy(sizes).to(device=env.device),
        "cube_pose_rel": torch.from_numpy(cube_pose_rel).to(device=env.device),
    }
    for key, value in extra.items():
        cache[key] = torch.from_numpy(value).to(device=env.device)
    if "joint_pos" not in cache:
        print(f"[hand_cube] 缓存 '{cache_path}' 无 joint_pos/joint_vel/cmd_targets，仅恢复物体状态（来源格式）")
    setattr(env, "_hand_cube_grasp_cache", cache)
    setattr(env, "_hand_cube_grasp_cache_path", cache_path)
    print(f"[hand_cube] loaded grasp cache '{cache_path}' with {n} entries")
    return cache


@requires_model_fields("geom_size")
def randomize_cube_size(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    size_scale_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_CUBE_CFG,
) -> None:
    """Randomize cube geom size per environment using isotropic scale.

    This is intended for startup/reset events. When used with ``mode="startup"``,
    each parallel env gets one persistent cube size for the full run.
    """
    env_ids = _resolve_env_ids(env, env_ids)
    geom_ids = _resolve_geom_ids(env, asset_cfg)

    default_geom_size = env.sim.get_default_field("geom_size")[geom_ids]
    default_geom_size = default_geom_size.unsqueeze(0).expand(len(env_ids), -1, -1)

    scale = sample_uniform(
        size_scale_range[0],
        size_scale_range[1],
        (len(env_ids), 1, 1),
        device=env.device,
    )
    env.sim.model.geom_size[env_ids[:, None], geom_ids[None, :], :] = default_geom_size * scale


@requires_model_fields("geom_size")
def reset_from_grasp_cache(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice | None,
    cache_file: str,
    pose_range: dict[str, tuple[float, float]] | None = None,
    scale_list: tuple[float, ...] | list[float] | None = None,
    scale_jitter: float = 0.025,
    cube_cfg: SceneEntityCfg = _DEFAULT_CUBE_CFG,
    robot_cfg: SceneEntityCfg | None = None,
    palm_body_name: str = "palm",
    action_name: str = "joint_pos",
) -> None:
    """Reset hand state + cube size/pose from cache.

    B2_v4 全状态协议（GUIDE 5.7）：``cube_pose_rel`` 为 **palm_frame 系**位姿
    （掌框与世界轴对齐，原点在掌心），同时恢复缓存的手部关节角/速度并把
    命令目标按动作契约回灌（stage_restored_reset_target）。
    来源格式缓存（无关节键、env 原点系 pose）不受影响：缺 robot_cfg 时
    保持旧行为。
    """
    if robot_cfg is None:
        raise ValueError(
            "reset_from_grasp_cache 需要 robot_cfg（palm 系全状态恢复）。"
            "来源方案的 env 原点系恢复不适用于 B2_v4。"
        )
    env_ids = _resolve_env_ids(env, env_ids)
    if len(env_ids) == 0:
        return

    cache = _load_grasp_cache(env, cache_file)
    if cache is None:
        # Missing cache: leave default reset events in control.
        return

    cube: Entity = env.scene[cube_cfg.name]

    cache_sizes = cache["cube_size"]
    cache_cube_pose_rel = cache["cube_pose_rel"]
    if cache_sizes.numel() == 0:
        raise ValueError("Grasp cache is empty.")

    geom_ids = _resolve_geom_ids(env, cube_cfg)
    if scale_list is not None and len(scale_list) > 0:
        scales = torch.tensor(scale_list, device=env.device, dtype=cache_sizes.dtype)
        env_bucket = env_ids.to(torch.long) % len(scales)
        base_scale = scales[env_bucket]
        sampled_scale = sample_uniform(
            base_scale - scale_jitter,
            base_scale + scale_jitter,
            (len(env_ids),),
            device=env.device,
        )

        default_geom_size = env.sim.get_default_field("geom_size")[geom_ids, 0].mean()
        selected_sizes = sampled_scale * default_geom_size

        # Pick nearest cache pose for sampled size using sorted search.
        sorted_sizes, sorted_order = torch.sort(cache_sizes)
        insert_idx = torch.searchsorted(sorted_sizes, selected_sizes)
        left_idx = torch.clamp(insert_idx - 1, min=0)
        right_idx = torch.clamp(insert_idx, max=sorted_sizes.numel() - 1)
        left_diff = torch.abs(sorted_sizes[left_idx] - selected_sizes)
        right_diff = torch.abs(sorted_sizes[right_idx] - selected_sizes)
        nearest_sorted_idx = torch.where(left_diff <= right_diff, left_idx, right_idx)
        chosen_cache_ids = sorted_order[nearest_sorted_idx]
    else:
        chosen_cache_ids = torch.randint(cache_sizes.numel(), (len(env_ids),), device=env.device)
        selected_sizes = cache_sizes[chosen_cache_ids]

    # Set per-env cube half-size. Applies isotropically to all target geoms.
    selected_geom_sizes = selected_sizes[:, None, None].expand(-1, len(geom_ids), 3)
    env.sim.model.geom_size[env_ids[:, None], geom_ids[None, :], :] = selected_geom_sizes

    cube_pose_rel = cache_cube_pose_rel[chosen_cache_ids].clone()

    robot: Entity = env.scene[robot_cfg.name]
    if len(robot_cfg.body_ids) != 1:
        raise ValueError(f"palm_body_name='{palm_body_name}' 必须唯一匹配一个 body")
    # palm_frame 原点即 palm body 原点，且与世界轴对齐（GUIDE 5.5）：
    # cube 世界位姿 = palm 位姿 ∘ palm 系相对位姿（泛化写成四元数复合，不依赖对齐假设）
    palm_pose_w = robot.data.body_link_pose_w[env_ids, robot_cfg.body_ids[0]]
    cube_pose_w = cube_pose_rel.clone()
    cube_pose_w[:, 0:3] += palm_pose_w[:, 0:3]
    cube_pose_w[:, 3:7] = quat_mul(palm_pose_w[:, 3:7], cube_pose_w[:, 3:7])

    # 手部关节角/速度恢复（缓存顺序 = 实体关节顺序：thumb→little J1..J4，GUIDE 5.2）
    if "joint_pos" in cache:
        n_joints = cache["joint_pos"].shape[1]
        entity_joints = robot.joint_names
        if len(entity_joints) != n_joints:
            raise ValueError(
                f"缓存关节数 {n_joints} 与实体关节数 {len(entity_joints)} 不一致，"
                "确认缓存由本项目 generate_grasp_cache.py 生成"
            )
        robot.write_joint_state_to_sim(
            cache["joint_pos"][chosen_cache_ids],
            cache["joint_vel"][chosen_cache_ids] if "joint_vel" in cache
            else torch.zeros_like(cache["joint_pos"][chosen_cache_ids]),
            env_ids=env_ids,
        )
        # 缓存命令目标按同一动作契约回灌（GUIDE 3.4）：先写 _target 再交给
        # ActionManager.reset 的覆盖机制（stage_restored_reset_target）
        if "cmd_targets" in cache:
            term = env.action_manager.get_term(action_name)
            stage = getattr(term, "stage_restored_reset_target", None)
            if stage is not None:
                term._target[env_ids] = cache["cmd_targets"][chosen_cache_ids]
                stage(env_ids)
            else:
                print("[hand_cube] 动作项无 stage_restored_reset_target，跳过命令回灌")

    if pose_range is None:
        pose_range = {}
    pos_delta = torch.stack(
        [
            sample_uniform(*pose_range.get("x", (0.0, 0.0)), len(env_ids), device=env.device),
            sample_uniform(*pose_range.get("y", (0.0, 0.0)), len(env_ids), device=env.device),
            sample_uniform(*pose_range.get("z", (0.0, 0.0)), len(env_ids), device=env.device),
        ],
        dim=-1,
    )
    cube_pose_w[:, 0:3] += pos_delta

    roll_delta = sample_uniform(
        *pose_range.get("roll", (0.0, 0.0)),
        len(env_ids),
        device=env.device,
    )
    pitch_delta = sample_uniform(
        *pose_range.get("pitch", (0.0, 0.0)),
        len(env_ids),
        device=env.device,
    )
    yaw_delta = sample_uniform(
        *pose_range.get("yaw", (0.0, 0.0)),
        len(env_ids),
        device=env.device,
    )
    delta_quat = quat_from_euler_xyz(roll_delta, pitch_delta, yaw_delta)
    cube_pose_w[:, 3:7] = quat_mul(cube_pose_w[:, 3:7], delta_quat)

    cube.write_root_link_pose_to_sim(cube_pose_w, env_ids=env_ids)
    cube.write_root_link_velocity_to_sim(
        torch.zeros((len(env_ids), 6), device=env.device),
        env_ids=env_ids,
    )


@requires_model_fields("geom_friction")
def randomize_shared_contact_friction(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice | None,
    friction_range: tuple[float, float],
    hand_cfg: SceneEntityCfg = SceneEntityCfg("robot", geom_names=(".*",)),
    cube_cfg: SceneEntityCfg = _DEFAULT_CUBE_CFG,
    axes: tuple[int, ...] = (0,),
) -> None:
    """Randomize contact friction with one shared sample per env.

    Applies the same sampled friction value to all selected hand and cube geoms
    for each environment, similar to LEAPSim's hand/object shared-friction
    randomization.
    """
    env_ids = _resolve_env_ids(env, env_ids)
    if len(env_ids) == 0:
        return

    hand_geom_ids = _resolve_geom_ids(env, hand_cfg)
    cube_geom_ids = _resolve_geom_ids(env, cube_cfg)
    if len(hand_geom_ids) == 0 or len(cube_geom_ids) == 0:
        return

    friction = sample_uniform(
        friction_range[0],
        friction_range[1],
        (len(env_ids), 1),
        device=env.device,
    )

    for axis in axes:
        env.sim.model.geom_friction[env_ids[:, None], hand_geom_ids[None, :], axis] = friction
        env.sim.model.geom_friction[env_ids[:, None], cube_geom_ids[None, :], axis] = friction


_RC_POOL: dict = {}
