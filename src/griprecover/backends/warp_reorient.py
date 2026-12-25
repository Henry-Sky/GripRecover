"""Batched MJWarp physics with the existing 60/20 observation/action contract."""

import hashlib
import json
from pathlib import Path

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
import yaml

from griprecover.contacts.interfinger import pair_index
from griprecover.envs.reorient_shaping import (
    relative_rotation6d,
    task_without_rewards,
    tilt_cosine,
    tilt_speed_squared,
)
from griprecover.envs.rewards import reorient_reward_values
from griprecover.envs.tasks import make_task
from griprecover.policies.joint_delta import decode_delta, delta_scale
from griprecover.robots.wuji import ROOT


def quaternion_multiply(a, b):
    w = a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(-1, keepdim=True)
    v = (
        a[..., :1] * b[..., 1:]
        + b[..., :1] * a[..., 1:]
        + torch.linalg.cross(a[..., 1:], b[..., 1:])
    )
    return torch.cat((w, v), -1)


class WarpReorientBatch:
    def __init__(
        self, config, bank, count, *, device="cuda:0", contacts=128, constraints=512
    ):
        wp.config.kernel_cache_dir = str(Path(".cache/warp").resolve())
        wp.init()
        self.device = torch.device(device)
        self.count = count
        self.reference = make_task(config)
        env = self.reference
        env.reset(seed=40000)
        self.cpu_model = env.model
        self.dt = env.hand.control_timestep
        self.substeps = env.hand.substeps
        self.task = env.reorient_config
        self.action_control = config.get("action_control")
        self.curriculum = config.get("curriculum")
        self.reset_mix = config.get("reset_mix")
        self.training_step = 0
        self.hold = env.config["hold"]
        self.generator = torch.Generator(device=device).manual_seed(config["seed"])
        self.wp_device = wp.get_device(device)
        self.stream = wp.get_stream(self.wp_device)
        torch.cuda.set_stream(wp.stream_to_torch(self.stream))
        path = Path(bank)
        manifest = json.loads((path / "manifest.json").read_text())
        assert manifest["complete"]
        if (
            hashlib.sha256((path / "bank.npz").read_bytes()).hexdigest()
            != manifest["sha256"]
        ):
            raise ValueError("Reset bank digest differs")
        bank_task = yaml.safe_load(
            (ROOT / manifest["config"]["task_config"]).read_text()
        )
        if (
            task_without_rewards(bank_task) != task_without_rewards(self.task)
            or manifest["config"]["task"] != config["task"]
            or manifest["config"]["variation"] != config["variation"]
        ):
            raise ValueError("Reset bank physics, goals or reset protocol differ")
        loaded = np.load(path / "bank.npz")
        self.bank_manifest = manifest
        self.bank = {
            k: self.tensor(loaded[k])
            for k in ("qpos", "qvel", "qacc_warmstart", "ctrl", "state", "target")
        }
        self.bank_seeds = loaded["seed"]
        self.bank_kinds = self.tensor(
            loaded["kind"] if "kind" in loaded else np.zeros(len(self.bank_seeds)),
            torch.long,
        )
        self.full_ids = (self.bank_kinds == 0).nonzero().flatten()
        self.near_ids = (self.bank_kinds == 1).nonzero().flatten()
        self.stalled_ids = (self.bank_kinds == 2).nonzero().flatten()
        self.bank_directions = (
            self.tensor(loaded["direction"], torch.long)
            if "direction" in loaded
            else None
        )
        self.full_positive_probability = None
        if self.reset_mix is not None:
            if (
                set(self.reset_mix) != {"full", "near", "stalled"}
                or any(v < 0 or not np.isfinite(v) for v in self.reset_mix.values())
                or not np.isclose(sum(self.reset_mix.values()), 1)
                or self.reset_mix["full"] < 0.5
            ):
                raise ValueError("Invalid precision reset mixture")
            for key, ids in zip(
                ("full", "near", "stalled"),
                (self.full_ids, self.near_ids, self.stalled_ids),
                strict=True,
            ):
                if self.reset_mix[key] and not len(ids):
                    raise ValueError(f"No audited states for reset group: {key}")
            if config.get("balance_reset_directions"):
                if self.bank_directions is None:
                    raise ValueError(
                        "Direction balancing requires audited direction labels"
                    )
                auxiliary_positive = sum(
                    self.reset_mix[key]
                    * float((self.bank_directions[ids] > 0).float().mean())
                    for key, ids in (
                        ("near", self.near_ids),
                        ("stalled", self.stalled_ids),
                    )
                    if self.reset_mix[key]
                )
                self.full_positive_probability = (
                    0.5 - auxiliary_positive
                ) / self.reset_mix["full"]
                if not 0 <= self.full_positive_probability <= 1:
                    raise ValueError(
                        "Cannot balance directions with this reset mixture"
                    )
        if not len(self.full_ids) or (self.curriculum and not len(self.near_ids)):
            raise ValueError(
                "Curriculum requires both full and verified near-goal states"
            )
        self.q_indices = self.tensor(env.hand.qpos_indices, torch.long)
        self.v_indices = self.tensor(env.hand.qvel_indices, torch.long)
        self.actuator_ids = self.tensor(env.hand.actuator_ids, torch.long)
        self.lower, self.upper = (
            self.tensor(env.hand.lower),
            self.tensor(env.hand.upper),
        )
        self.palm_rotation = self.tensor(env.data.xmat[env.palm_body].reshape(3, 3))
        self.palm_position = self.tensor(env.data.xpos[env.palm_body])
        self.up = tuple(
            env.data.xmat[env.palm_body].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])
        )
        inverse = env.data.xquat[env.palm_body].copy()
        inverse[1:] *= -1
        self.inverse_palm = self.tensor(inverse).expand(count, -1)
        self.object_body = env.object_body
        self.object_geom = env._object_geom
        self.floor_geom = env.contact_reader.floor_geom
        self.regions = self.tensor(env.contact_reader.geom_regions, torch.long)
        self.threshold = env.config["contact_force_threshold_n"]
        self.reference_action = self.tensor(env.reference_action)
        self.elapsed = torch.zeros(count, device=device, dtype=torch.int64)
        self.stable_steps = torch.zeros_like(self.elapsed)
        self.episode_returns = torch.zeros(count, device=device)
        self.bank_ids = torch.zeros_like(self.elapsed)
        self.target = torch.zeros((count, 7), device=device)
        self.previous_error = torch.zeros(count, device=device)
        self.previous_action = self.reference_action.expand(count, -1).clone()
        with wp.ScopedStream(self.stream):
            self.model = mjw.put_model(env.model)
            self.data = mjw.make_data(
                env.model, nworld=count, nconmax=contacts, njmax=constraints
            )
            self.contact_ids = wp.array(
                np.arange(self.data.naconmax), dtype=wp.int32, device=device
            )
            self.forces = wp.zeros(
                self.data.naconmax, dtype=wp.spatial_vector, device=device
            )
        self.views = {
            k: wp.to_torch(getattr(self.data, k))
            for k in (
                "qpos",
                "qvel",
                "qacc_warmstart",
                "ctrl",
                "time",
                "xpos",
                "xquat",
                "cvel",
                "subtree_com",
                "overflow",
                "nacon",
            )
        }
        self.contact_views = {
            k: wp.to_torch(getattr(self.data.contact, k))
            for k in ("geom", "worldid", "dist")
        }
        self.force_view = wp.to_torch(self.forces)
        self.ids = torch.arange(self.data.naconmax, device=device)
        self.graph = None
        self.reset(torch.ones(count, device=device, dtype=torch.bool))
        with wp.ScopedStream(self.stream):
            self._physics()
        torch.cuda.synchronize(self.device)
        with wp.ScopedCapture(stream=self.stream) as capture:
            self._physics()
        self.graph = capture.graph
        self.reset(torch.ones(count, device=device, dtype=torch.bool))

    def _physics(self):
        for _ in range(self.substeps):
            mjw.step(self.model, self.data)
        mjw.forward(self.model, self.data)
        mjw.contact_force(self.model, self.data, self.contact_ids, False, self.forces)

    @torch.no_grad()
    def near_probability(self):
        if self.reset_mix is not None:
            return self.reset_mix["near"] + self.reset_mix["stalled"]
        probability = 0.0
        for stage in (self.curriculum or {}).get("schedule", []):
            if self.training_step >= stage["from_step"]:
                probability = stage["near_probability"]
        if not 0 <= probability <= 1:
            raise ValueError("Invalid near-goal sampling probability")
        return probability

    def sample_bank_ids(self, number):
        if self.reset_mix is not None:
            groups = torch.multinomial(
                self.tensor([self.reset_mix[k] for k in ("full", "near", "stalled")]),
                number,
                replacement=True,
                generator=self.generator,
            )
            ids = torch.empty(number, device=self.device, dtype=torch.long)
            for kind, pool in enumerate(
                (self.full_ids, self.near_ids, self.stalled_ids)
            ):
                mask = groups == kind
                size = int(mask.sum())
                if size:
                    ids[mask] = pool[
                        torch.randint(
                            len(pool),
                            (size,),
                            generator=self.generator,
                            device=self.device,
                        )
                    ]
                    if kind == 0 and self.full_positive_probability is not None:
                        chosen_positive = (
                            torch.rand(
                                size, generator=self.generator, device=self.device
                            )
                            < self.full_positive_probability
                        )
                        full_choices = ids[mask]
                        for sign, which in (
                            (1, chosen_positive),
                            (-1, ~chosen_positive),
                        ):
                            candidates = self.full_ids[
                                self.bank_directions[self.full_ids] == sign
                            ]
                            amount = int(which.sum())
                            full_choices[which] = candidates[
                                torch.randint(
                                    len(candidates),
                                    (amount,),
                                    generator=self.generator,
                                    device=self.device,
                                )
                            ]
                        ids[mask] = full_choices
            return ids
        ids = self.full_ids[
            torch.randint(
                len(self.full_ids),
                (number,),
                generator=self.generator,
                device=self.device,
            )
        ]
        probability = self.near_probability()
        if probability:
            near = self.near_ids[
                torch.randint(
                    len(self.near_ids),
                    (number,),
                    generator=self.generator,
                    device=self.device,
                )
            ]
            mask = (
                torch.rand(number, generator=self.generator, device=self.device)
                < probability
            )
            ids = torch.where(mask, near, ids)
        return ids

    def tensor(self, value, dtype=torch.float32):
        return torch.as_tensor(value, device=self.device, dtype=dtype)

    @torch.no_grad()
    def reset(self, mask, bank_ids=None):
        number = int(mask.sum())
        if not number:
            return
        ids = (
            self.sample_bank_ids(number)
            if bank_ids is None
            else self.tensor(bank_ids, torch.long)
        )
        reset_mask = mask.to(torch.int32)
        with wp.ScopedStream(self.stream):
            mjw.reset_data(
                self.model, self.data, wp.from_torch(reset_mask, dtype=wp.int32)
            )
        for name in ("qpos", "qvel", "qacc_warmstart", "ctrl"):
            self.views[name][mask] = self.bank[name][ids]
        self.views["time"][mask] = 0
        self.target[mask] = self.bank["target"][ids]
        self.bank_ids[mask] = ids
        self.elapsed[mask] = 0
        self.stable_steps[mask] = 0
        self.episode_returns[mask] = 0
        self.previous_action[mask] = (
            2
            * (self.views["ctrl"][mask][:, self.actuator_ids] - self.lower)
            / (self.upper - self.lower)
            - 1
            if self.action_control
            else self.reference_action
        )
        with wp.ScopedStream(self.stream):
            mjw.forward(self.model, self.data)
            mjw.contact_force(
                self.model, self.data, self.contact_ids, False, self.forces
            )
        _, info = self.observe()
        if bool(info["failed"][mask].any()) or bool(
            (
                info["contact_fingers"][mask] < self.hold["required_contact_fingers"]
            ).any()
        ):
            raise RuntimeError("Transferred reset invalid on GPU; no hidden resampling")
        self.previous_error[mask] = info["error"][mask]

    @torch.no_grad()
    def observe(self):
        v = self.views
        if bool(v["overflow"].any()) or bool((v["nacon"] > self.data.naconmax).any()):
            raise FloatingPointError("Warp contact/constraint buffer overflow")
        if not bool(torch.isfinite(v["qpos"]).all() & torch.isfinite(v["qvel"]).all()):
            raise FloatingPointError("Nonfinite Warp state")
        position_world = v["xpos"][:, self.object_body]
        position = (position_world - self.palm_position) @ self.palm_rotation
        quaternion = quaternion_multiply(
            self.inverse_palm, v["xquat"][:, self.object_body]
        )
        velocity = v["cvel"][:, self.object_body]
        angular = velocity[:, :3] @ self.palm_rotation
        linear = velocity[:, 3:] @ self.palm_rotation
        state = torch.cat(
            (
                v["qpos"][:, self.q_indices],
                v["qvel"][:, self.v_indices],
                position,
                quaternion,
                linear,
                angular,
            ),
            -1,
        )
        error = 2 * torch.acos(
            (quaternion * self.target[:, 3:]).sum(-1).abs().clamp(0, 1)
        )
        position_error = (position - self.target[:, :3]).norm(dim=-1)
        cv = self.contact_views
        geom = cv["geom"].long()
        world = cv["worldid"].long().clamp(0, self.count - 1)
        is_object = (geom[:, 0] == self.object_geom) | (geom[:, 1] == self.object_geom)
        other = torch.where(
            geom[:, 0] == self.object_geom, geom[:, 1], geom[:, 0]
        ).clamp(0, len(self.regions) - 1)
        valid = (
            (self.ids < v["nacon"][0])
            & is_object
            & (self.force_view[:, 0] >= self.threshold)
        )
        region = self.regions[other]
        index = world * 6 + region.clamp_min(0)
        normals = torch.zeros(self.count * 6, device=self.device)
        normals.index_add_(
            0, index, torch.where(valid & (region >= 0), self.force_view[:, 0], 0)
        )
        contact_mask = normals.reshape(self.count, 6) > 0
        floor = torch.zeros(self.count, device=self.device)
        floor.index_add_(0, world, (valid & (other == self.floor_geom)).float())
        failed = (
            (floor > 0)
            | (position_world[:, 2] < self.hold["drop_height_world_m"])
            | (position.norm(dim=-1) > self.hold["recoverable_radius_m"])
        )
        fingers = contact_mask[:, :5].sum(-1)
        stable = (
            ~failed
            & (error <= self.hold["orientation_tolerance_rad"])
            & (position_error <= self.hold["position_tolerance_m"])
            & (linear.norm(dim=-1) <= self.hold["linear_speed_tolerance_m_s"])
            & (angular.norm(dim=-1) <= self.hold["angular_speed_tolerance_rad_s"])
            & (fingers >= self.hold["required_contact_fingers"])
        )
        info = {
            "error": error,
            "failed": failed,
            "stable": stable,
            "contact_fingers": fingers,
            "normal_force": normals.reshape(self.count, 6),
            "angular_speed": angular.norm(dim=-1),
            "position_error": position_error,
        }
        shaping = self.task.get("reward_shaping")
        if shaping:
            r1 = self.regions[geom[:, 0].clamp(0, len(self.regions) - 1)]
            r2 = self.regions[geom[:, 1].clamp(0, len(self.regions) - 1)]
            inter = (
                (self.ids < v["nacon"][0])
                & (r1 >= 0)
                & (r1 < 5)
                & (r2 >= 0)
                & (r2 < 5)
                & (r1 != r2)
                & (self.force_view[:, 0] >= self.threshold)
            )
            low, high = torch.minimum(r1, r2), torch.maximum(r1, r2)
            pair_ids = pair_index(low, high).clamp(0, 9)
            pair_forces = torch.zeros(self.count * 10, device=self.device)
            pair_forces.index_add_(
                0, world * 10 + pair_ids, torch.where(inter, self.force_view[:, 0], 0)
            )
            pair_forces = pair_forces.reshape(self.count, 10)
            unit_quat = quaternion / quaternion.norm(dim=-1, keepdim=True)
            unit_target = self.target[:, 3:] / self.target[:, 3:].norm(
                dim=-1, keepdim=True
            )
            info.update(
                collision_excess_force=(
                    pair_forces - shaping["collision_force_deadband_n"]
                )
                .clamp_min(0)
                .sum(-1),
                interfinger_pair_forces_n=pair_forces,
                interfinger_normal_force_n=pair_forces.sum(-1),
                tilt_rad=torch.acos(
                    tilt_cosine(unit_quat, unit_target, self.up).clamp(-1, 1)
                ),
                tilt_speed_sq=tilt_speed_squared(angular, self.up).clamp_min(0),
                grasp_valid=(~failed)
                & (fingers >= self.hold["required_contact_fingers"]),
            )
        pieces = [state, self.target]
        if self.action_control:
            pieces.append(
                2
                * (v["ctrl"][:, self.actuator_ids] - self.lower)
                / (self.upper - self.lower)
                - 1
            )
            pieces.append(
                torch.stack(
                    relative_rotation6d(
                        quaternion / quaternion.norm(dim=-1, keepdim=True),
                        self.target[:, 3:]
                        / self.target[:, 3:].norm(dim=-1, keepdim=True),
                    ),
                    -1,
                ).clamp(-1, 1)
            )
        return torch.cat(pieces, -1), info

    @torch.no_grad()
    def step(self, actions, *, auto_reset=True):
        executed = actions.clamp(-1, 1)
        if self.action_control:
            targets = decode_delta(
                executed,
                self.views["ctrl"][:, self.actuator_ids],
                self.views["qpos"][:, self.q_indices],
                self.lower,
                self.upper,
                delta_scale(self.previous_error, self.action_control, clip=torch.clamp)[
                    :, None
                ],
                self.action_control,
                clip=torch.clamp,
            )
            executed = 2 * (targets - self.lower) / (self.upper - self.lower) - 1
        else:
            targets = self.lower + (executed + 1) * 0.5 * (self.upper - self.lower)
        self.views["ctrl"][:, self.actuator_ids] = targets
        with wp.ScopedStream(self.stream):
            wp.capture_launch(self.graph)
        self.elapsed += 1
        observation, info = self.observe()
        self.stable_steps = torch.where(info["stable"], self.stable_steps + 1, 0)
        success = (~info["failed"]) & (
            self.stable_steps >= round(self.hold["consecutive_stable_s"] / self.dt)
        )
        terminated = success | info["failed"]
        truncated = (~terminated) & (
            self.elapsed >= round(self.hold["max_episode_s"] / self.dt)
        )
        shaping = self.task.get("reward_shaping")
        diagnostics = (
            {
                name: info[name]
                for name in (
                    "collision_excess_force",
                    "tilt_rad",
                    "tilt_speed_sq",
                    "grasp_valid",
                )
            }
            if shaping
            else {}
        )
        reward, terms = reorient_reward_values(
            progress=self.previous_error - info["error"],
            error=info["error"],
            action_change=(executed - self.previous_action).square().mean(-1),
            angular_speed=info["angular_speed"],
            stable=info["stable"],
            failed=info["failed"],
            success=success,
            dt=self.dt,
            weights=self.task["reward"],
            adaptive=self.task.get("adaptive_reward"),
            shaping=shaping,
            position_error=info["position_error"],
            contact_fingers=info["contact_fingers"],
            **diagnostics,
            clip=torch.clamp,
        )
        self.previous_error.copy_(info["error"])
        self.previous_action.copy_(executed)
        self.episode_returns += reward
        info.update(
            reward_terms=terms,
            success=success,
            stable_duration_s=self.stable_steps * self.dt,
            episode_return=self.episode_returns.clone(),
            episode_length=self.elapsed.clone(),
            bank_ids=self.bank_ids.clone(),
            reset_kinds=self.bank_kinds[self.bank_ids].clone(),
            terminal_observation=observation,
        )
        done = terminated | truncated
        if auto_reset and bool(done.any()):
            self.reset(done)
            observation, _ = self.observe()
        return observation, reward, terminated, truncated, info

    def close(self):
        self.reference.close()
