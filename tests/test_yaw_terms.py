"""Linux checks of copied task math and configs; no physical rollout or training."""

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

from mjlab.entity import EntityCfg  # noqa: E402
from mjlab.managers.reward_manager import RewardTermCfg  # noqa: E402
import mujoco  # noqa: E402

from pod.tasks.cube_yaw.cfg import make_cube_yaw_env_cfg  # noqa: E402
from pod.runners.ppo_cfg import cube_yaw_ppo_cfg  # noqa: E402
from pod.mdp.actions import JointPositionDeltaActionCfg, resolve_delta_ranges  # noqa: E402
from pod.tasks.cube_yaw.mdp.events import _load_grasp_cache  # noqa: E402
from pod.tasks.cube_yaw.mdp.rewards import object_yaw_finite_diff_clipped  # noqa: E402


def test_twenty_joint_delta_ranges_and_explicit_overrides():
    names = [f"joint_{index}" for index in range(20)]
    cfg = JointPositionDeltaActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        delta_min=-1 / 24,
        delta_max=1 / 24,
        delta_overrides={"joint_19": (-0.02, 0.03)},
    )
    lower, upper = resolve_delta_ranges(cfg, names)
    assert lower.shape == upper.shape == (20,)
    assert upper[0].item() == pytest.approx(1 / 24)
    assert lower[19].item() == pytest.approx(-0.02)
    cfg.delta_overrides = {"missing_joint": (-0.02, 0.03)}
    with pytest.raises(ValueError, match="matches no target"):
        resolve_delta_ranges(cfg, names)


def test_yaw_reward_sign_and_ten_percent_drift_gate():
    data = SimpleNamespace(
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        root_link_pos_w=torch.zeros((1, 3)),
    )
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        step_dt=0.05,
        episode_length_buf=torch.tensor([2]),
        scene={"cube": SimpleNamespace(data=data)},
    )
    cfg = RewardTermCfg(
        func=object_yaw_finite_diff_clipped,
        weight=1.25,
        params={"object_name": "cube", "history_steps": 1},
    )
    reward = object_yaw_finite_diff_clipped(cfg, env)
    yaw = -0.005
    data.root_link_quat_w[:] = torch.tensor([[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]])
    value = reward(env, "cube", history_steps=1)
    assert value.item() == pytest.approx(0.1, abs=1e-6)
    data.root_link_pos_w[0, 0] = 0.021
    yaw *= 2
    data.root_link_quat_w[:] = torch.tensor([[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]])
    assert reward(env, "cube", history_steps=1).item() == pytest.approx(0.01, abs=1e-6)


def test_config_requires_a_cache_and_binds_direction(tmp_path):
    kwargs = dict(
        robot_cfg=EntityCfg(spec_fn=mujoco.MjSpec),
        cube_cfg=EntityCfg(spec_fn=mujoco.MjSpec),
        grasp_cache_file=str(tmp_path / "cache.npz"),
        palm_body_name="base_link",
        palm_center_geom_expr="palm_.*",
        fingertip_geom_expr=".*_contact_4",
        minimum_height=0.14,
        nconmax=128,
        njmax=1024,
        effort_limit=0.5,
    )
    with pytest.raises(FileNotFoundError):
        make_cube_yaw_env_cfg(**kwargs)
    (tmp_path / "cache.npz").touch()  # The factory checks presence; it does not read cache arrays.
    for direction in (-1, 1):
        cfg = make_cube_yaw_env_cfg(**kwargs, direction=direction)
        assert cfg.metrics["rotation_progress"].params["direction"] == direction
        assert cfg.rewards["rotate_finite_diff"].params["negate_yaw_rate"] == (direction == -1)
        assert cfg.observations["actor"].history_length == 10
        assert cfg.decimation == 10
        assert cfg.episode_length_s == 20.0
        assert cfg.rewards["rotate_finite_diff"].params["drift_outside_factor"] == 0.1
    ppo = cube_yaw_ppo_cfg()
    assert ppo.actor.distribution_cfg["std_range"] == (0.05, 1.0)


def test_missing_cache_never_falls_back_to_a_different_reset(tmp_path):
    with pytest.raises(FileNotFoundError):
        _load_grasp_cache(SimpleNamespace(device="cpu"), str(tmp_path / "missing.npz"))
