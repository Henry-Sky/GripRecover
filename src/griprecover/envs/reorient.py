"""Cube target-orientation task; reuses Hold physics, contact and failure semantics."""

from pathlib import Path

import mujoco
import numpy as np
import yaml

from griprecover.contacts.interfinger import interfinger_forces
from griprecover.envs.hold import HoldEnv
from griprecover.envs.reorient_shaping import (
    tilt_cosine,
    tilt_speed_squared,
    validate_shaping,
)
from griprecover.envs.rewards import reorient_reward
from griprecover.robots.wuji import ROOT

DEFAULT_CONFIG = ROOT / "configs/tasks/reorient.yaml"


class ReorientEnv(HoldEnv):
    """A task interface, not a trained or verified target-reaching controller."""

    def __init__(
        self, config_path: Path = DEFAULT_CONFIG, *, variation="nominal"
    ) -> None:
        self.reorient_config = yaml.safe_load(Path(config_path).read_text())
        cfg = self.reorient_config
        validate_shaping(cfg.get("reward_shaping"))
        if cfg["schema_version"] != 1:
            raise ValueError("Unsupported Reorient configuration schema")
        axis = np.asarray(cfg["target"]["axis_palm"], dtype=float)
        if (
            axis.shape != (3,)
            or not np.isfinite(axis).all()
            or np.linalg.norm(axis) == 0
        ):
            raise ValueError("Expected a finite non-zero target axis")
        self.target_axis = axis / np.linalg.norm(axis)
        low, high = cfg["target"]["angle_range_deg"]
        success = cfg["success"]
        if not 0 < success["orientation_tolerance_deg"] < low <= high < 180:
            raise ValueError("Goals must exceed tolerance and remain below 180 degrees")
        if success["consecutive_stable_s"] <= 0 or success["max_episode_s"] <= 0:
            raise ValueError("Expected positive Reorient durations")
        super().__init__(
            ROOT / cfg["hold_config"], object_name="cube", variation=variation
        )
        self.config["reorient"] = cfg
        self.config["hold"].update(
            orientation_tolerance_rad=float(
                np.deg2rad(success["orientation_tolerance_deg"])
            ),
            consecutive_stable_s=success["consecutive_stable_s"],
            max_episode_s=success["max_episode_s"],
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.initial_pose = self.target_pose.copy()
        target = self.reorient_config["target"]
        angle = self.np_random.uniform(*target["angle_range_deg"])
        if target["random_direction"] and self.np_random.integers(2) == 0:
            angle = -angle
        self.target_angle_rad = float(np.deg2rad(angle))
        delta = np.zeros(4)
        mujoco.mju_axisAngle2Quat(delta, self.target_axis, self.target_angle_rad)
        # Both quaternions are in the fixed palm frame: rotate about a palm axis.
        mujoco.mju_mulQuat(self.target_pose[3:], delta, self.initial_pose[3:])
        obs, info = self._observe()
        self._previous_orientation_error = info["orientation_error_rad"]
        info.update(task="reorient", target_angle_rad=self.target_angle_rad)
        return obs, info

    def step(self, action):
        previous_action = self._last_action.copy() if self._has_reset else None
        obs, _, terminated, truncated, info = super().step(action)
        progress = self._previous_orientation_error - info["orientation_error_rad"]
        self._previous_orientation_error = info["orientation_error_rad"]
        weights = self.reorient_config["reward"]
        shaping = self.reorient_config.get("reward_shaping")
        diagnostics = {}
        if shaping:
            up = self.data.xmat[self.palm_body].reshape(3, 3).T @ np.array(
                [0.0, 0.0, 1.0]
            )
            quaternion = obs["state"][43:47].astype(float)
            quaternion /= np.linalg.norm(quaternion)
            target_quaternion = self.target_pose[3:]
            cosine = tilt_cosine(quaternion, target_quaternion, up)
            pair_forces = interfinger_forces(
                self.model,
                self.data,
                self.contact_reader.geom_regions,
                self.config["contact_force_threshold_n"],
            )
            diagnostics = {
                "collision_excess_force": float(
                    np.maximum(
                        pair_forces - shaping["collision_force_deadband_n"], 0
                    ).sum()
                ),
                "tilt_rad": float(np.arccos(np.clip(cosine, -1, 1))),
                "tilt_speed_sq": float(
                    max(0, tilt_speed_squared(obs["state"][50:53], up))
                ),
                "grasp_valid": not info["failed"]
                and info["contact_fingers"]
                >= self.config["hold"]["required_contact_fingers"],
            }
            info["shaping_metrics"] = {
                **diagnostics,
                "interfinger_pair_forces_n": pair_forces.tolist(),
                "interfinger_normal_force_n": float(pair_forces.sum()),
            }
        reward, terms = reorient_reward(
            progress=progress,
            error=info["orientation_error_rad"],
            action_change=float(
                np.mean((info["executed_action"] - previous_action) ** 2)
            ),
            angular_speed=info["stability_angular_speed_rad_s"],
            stable=info["is_stable"],
            failed=info["failed"],
            success=info["is_success"],
            dt=self.hand.control_timestep,
            weights=weights,
            adaptive=self.reorient_config.get("adaptive_reward"),
            shaping=shaping,
            position_error=info["position_error_m"],
            contact_fingers=info["contact_fingers"],
            **diagnostics,
        )
        info.update(
            task="reorient",
            angular_progress_rad=progress,
            target_angle_rad=self.target_angle_rad,
            reward_terms=terms,
        )
        return obs, float(reward), terminated, truncated, info
