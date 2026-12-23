"""Signed, unwrapped axial rotation, with controlled motion at completion."""

from pathlib import Path

import mujoco
import numpy as np
import yaml
from gymnasium import spaces

from griprecover.envs.hold import HoldEnv
from griprecover.robots.wuji import ROOT


def wrap_angle(angle):
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def twist_angle(relative_quaternion, axis):
    w = relative_quaternion[0]
    projection = np.dot(relative_quaternion[1:], axis)
    if np.hypot(w, projection) < 1e-8:
        raise ValueError("Undefined axial twist")
    return wrap_angle(2 * np.arctan2(projection, w))


class RotateEnv(HoldEnv):
    def __init__(
        self, config_path=ROOT / "configs/tasks/rotate.yaml", *, variation="nominal"
    ):
        self.rotate_config = yaml.safe_load(Path(config_path).read_text())
        self.rotation = self.rotate_config["rotation"]
        axis = np.asarray(self.rotation["axis_palm"], dtype=float)
        if (
            axis.shape != (3,)
            or not np.isfinite(axis).all()
            or np.linalg.norm(axis) == 0
        ):
            raise ValueError("Expected a finite nonzero rotation axis")
        self.axis = axis / np.linalg.norm(axis)
        self._rotation_active = False
        super().__init__(ROOT / self.rotate_config["hold_config"], variation=variation)
        self.config["rotate"] = self.rotate_config
        self.observation_space["rotation_goal"] = spaces.Box(
            -np.inf, np.inf, (9,), dtype=np.float32
        )

    def _rotation_state(self):
        _, quaternion, velocity = self._object_state()
        inverse = self.initial_quaternion.copy()
        inverse[1:] *= -1
        relative = np.zeros(4)
        mujoco.mju_mulQuat(relative, quaternion, inverse)
        matrix = np.zeros(9)
        mujoco.mju_quat2Mat(matrix, relative)
        tilt = float(
            np.arccos(np.clip(self.axis @ matrix.reshape(3, 3) @ self.axis, -1, 1))
        )
        axial = float(velocity[3:] @ self.axis)
        perpendicular = float(np.linalg.norm(velocity[3:] - axial * self.axis))
        return relative, tilt, axial, perpendicular

    def _observe(self):
        obs, info = super()._observe()
        if not self._rotation_active:
            return obs, info
        _, tilt, axial, perpendicular = self._rotation_state()
        cfg = self.rotation
        if (
            self.tilt_steps * self.hand.control_timestep + 1e-9
            >= cfg["failure_tilt_duration_s"]
        ):
            info.update(failed=True, failure_reason="axis_tilt")
        if self.invalid_twist:
            info.update(failed=True, failure_reason="undefined_rotation")
        controlled = (
            not info["failed"]
            and info["position_error_m"] <= self.config["hold"]["position_tolerance_m"]
            and info["linear_speed_m_s"]
            <= self.config["hold"]["linear_speed_tolerance_m_s"]
            and abs(self.direction * axial - cfg["speed_rad_s"])
            <= cfg["speed_tolerance_rad_s"]
            and perpendicular <= cfg["perpendicular_speed_tolerance_rad_s"]
            and tilt <= np.deg2rad(cfg["tilt_tolerance_deg"])
            and info["contact_fingers"]
            >= self.config["hold"]["required_contact_fingers"]
        )
        obs["rotation_goal"] = np.asarray(
            [
                *self.target_pose[:3],
                *self.axis,
                self.direction * cfg["speed_rad_s"],
                self.unwrapped_angle,
                self.direction * cfg["required_angle_rad"],
            ],
            dtype=np.float32,
        )
        info.update(
            task="rotate",
            is_stable=bool(controlled),
            net_rotation_rad=self.direction * self.unwrapped_angle,
            axial_speed_rad_s=axial,
            axis_tilt_rad=tilt,
            direction=self.direction,
        )
        return obs, info

    def reset(self, *, seed=None, options=None):
        self._rotation_active = False
        super().reset(seed=seed, options=options)
        self.initial_quaternion = self.target_pose[3:].copy()
        self.direction = (
            -1
            if self.rotation["random_direction"] and self.np_random.integers(2) == 0
            else 1
        )
        self.unwrapped_angle = self.previous_twist = 0.0
        self.tilt_steps = 0
        self.invalid_twist = False
        self._rotation_active = True
        return self._observe()

    def step(self, action):
        if not self._has_reset or self._done:
            raise RuntimeError("Call reset() before stepping a new episode")
        action = self.hand.targets_to_action(
            self.hand.action_to_targets(action)
        ).astype(np.float32)
        change = float(np.mean((action - self._last_action) ** 2))
        self.hand.step(action)
        self.elapsed_steps += 1
        relative, tilt, axial, _ = self._rotation_state()
        delta = 0.0
        try:
            current = twist_angle(relative, self.axis)
            delta = wrap_angle(current - self.previous_twist)
            self.unwrapped_angle += delta
            self.previous_twist = current
        except ValueError:
            self.invalid_twist = True
        self.tilt_steps = (
            self.tilt_steps + 1
            if tilt > np.deg2rad(self.rotation["failure_tilt_deg"])
            else 0
        )
        obs, info = self._observe()
        self.stable_steps = self.stable_steps + 1 if info["is_stable"] else 0
        stable_s = self.stable_steps * self.hand.control_timestep
        success = bool(
            not info["failed"]
            and info["net_rotation_rad"] >= self.rotation["required_angle_rad"]
            and stable_s + 1e-9 >= self.rotation["consecutive_controlled_s"]
        )
        terminated = bool(success or info["failed"])
        truncated = bool(
            not terminated
            and info["elapsed_s"] + 1e-9 >= self.rotation["max_episode_s"]
        )
        weights = self.rotate_config["reward"]
        reward = (
            weights["progress"] * self.direction * delta
            - weights["speed_error"]
            * abs(self.direction * axial - self.rotation["speed_rad_s"])
            - weights["tilt_error"] * tilt
            - weights["position_error"] * info["position_error_m"]
            - weights["action_change"] * change
            - weights["failure"] * info["failed"]
            + weights["success"] * success
        )
        self._last_action = action.copy()
        self._done = terminated or truncated
        info.update(
            is_success=success,
            stable_duration_s=stable_s,
            executed_action=action.copy(),
        )
        return obs, float(reward), terminated, truncated, info
