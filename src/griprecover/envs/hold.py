"""CPU Hold task with a free rigid cube and a reproducible scripted grasp reset."""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import yaml
from gymnasium import spaces

from griprecover.contacts.features import ObjectContacts
from griprecover.robots.wuji import ROOT, WujiHand

DEFAULT_CONFIG = ROOT / "configs/tasks/hold.yaml"


class HoldEnv(gym.Env):
    """Simulator-state observations; a position-hold controller is the first baseline."""

    metadata = {"render_modes": []}

    def __init__(self, config_path: Path = DEFAULT_CONFIG) -> None:
        self.config = yaml.safe_load(Path(config_path).read_text())
        if self.config["schema_version"] != 1:
            raise ValueError("Unsupported Hold configuration schema")
        self.hand = WujiHand(configure_scene=self._configure_scene)
        self.model, self.data = self.hand.model, self.hand.data
        self.object_body = self.model.body("object").id
        self.object_qpos = int(self.model.joint("object_free").qposadr[0])
        self.palm_body = self.model.body("right_palm_link").id
        self.contact_reader = ObjectContacts(
            self.model, self.config["contact_force_threshold_n"]
        )
        self.grasp_targets = self.hand._vector(self.config["grasp_position_rad"])
        if np.any(self.grasp_targets < self.hand.lower) or np.any(
            self.grasp_targets > self.hand.upper
        ):
            raise ValueError("Grasp targets violate the robot control limits")
        self.reference_action = self.hand.targets_to_action(self.grasp_targets).astype(
            np.float32
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(20,), dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "state": spaces.Box(-np.inf, np.inf, shape=(53,), dtype=np.float32),
                "target_pose": spaces.Box(
                    -np.inf, np.inf, shape=(7,), dtype=np.float32
                ),
                "contact_mask": spaces.Box(0.0, 1.0, shape=(6,), dtype=np.float32),
                "normal_force": spaces.Box(0.0, np.inf, shape=(6,), dtype=np.float32),
                "contact_position": spaces.Box(
                    -np.inf, np.inf, shape=(6, 3), dtype=np.float32
                ),
            }
        )
        self._has_reset = False
        self._done = False

    def _configure_scene(self, spec: mujoco.MjSpec) -> None:
        palm = spec.body("right_palm_link")
        palm.pos = self.config["base_position_m"]
        palm.quat = self.config["base_quaternion_wxyz"]
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, np.asarray(palm.quat))
        position = np.asarray(palm.pos) + rotation.reshape(3, 3) @ np.asarray(
            self.config["object"]["initial_position_palm_m"]
        )
        body = spec.worldbody.add_body(name="object", pos=position)
        body.add_freejoint(name="object_free")
        obj = self.config["object"]
        body.add_geom(
            name="object_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[obj["half_size_m"]] * 3,
            mass=obj["mass_kg"],
            friction=obj["friction"],
            rgba=[0.95, 0.4, 0.1, 1],
            group=2,
            # Interact with both upstream physical collision groups, never visual geoms.
            contype=4,
            conaffinity=3,
        )

    def _object_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rotation = self.data.xmat[self.palm_body].reshape(3, 3)
        position = rotation.T @ (
            self.data.xpos[self.object_body] - self.data.xpos[self.palm_body]
        )
        palm_inverse = self.data.xquat[self.palm_body].copy()
        palm_inverse[1:] *= -1
        quaternion = np.zeros(4)
        mujoco.mju_mulQuat(quaternion, palm_inverse, self.data.xquat[self.object_body])
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.object_body,
            velocity,
            0,
        )
        # Return linear then angular velocity, both in the fixed palm frame.
        local_velocity = np.concatenate(
            (rotation.T @ velocity[3:], rotation.T @ velocity[:3])
        )
        return position, quaternion, local_velocity

    def _observe(self) -> tuple[dict, dict]:
        mujoco.mj_forward(self.model, self.data)
        position, quaternion, velocity = self._object_state()
        contacts = self.contact_reader.read(self.data)
        obs = {
            "state": np.concatenate(
                (
                    self.data.qpos[self.hand.qpos_indices],
                    self.data.qvel[self.hand.qvel_indices],
                    position,
                    quaternion,
                    velocity,
                )
            ).astype(np.float32),
            "target_pose": self.target_pose.astype(np.float32).copy(),
            "contact_mask": contacts["mask"].copy(),
            "normal_force": contacts["normal_force_n"].copy(),
            "contact_position": contacts["position_palm_m"].copy(),
        }
        angle = 2 * np.arccos(
            np.clip(abs(np.dot(quaternion, self.target_pose[3:])), 0, 1)
        )
        hold = self.config["hold"]
        position_error = float(np.linalg.norm(position - self.target_pose[:3]))
        failed = bool(
            self.data.xpos[self.object_body, 2] < hold["drop_height_world_m"]
            or np.linalg.norm(position) > hold["recoverable_radius_m"]
            or contacts["floor_contact"]
        )
        contact_fingers = int(np.count_nonzero(contacts["mask"][:5]))
        linear_speed = float(np.linalg.norm(velocity[:3]))
        angular_speed = float(np.linalg.norm(velocity[3:]))
        stable = bool(
            not failed
            and position_error <= hold["position_tolerance_m"]
            and angle <= hold["orientation_tolerance_rad"]
            and linear_speed <= hold["linear_speed_tolerance_m_s"]
            and angular_speed <= hold["angular_speed_tolerance_rad_s"]
            and contact_fingers >= hold["required_contact_fingers"]
        )
        info = {
            "position_error_m": position_error,
            "orientation_error_rad": float(angle),
            "linear_speed_m_s": linear_speed,
            "angular_speed_rad_s": angular_speed,
            "contact_fingers": contact_fingers,
            "contacts": contacts,
            "is_stable": stable,
            "failed": failed,
            "elapsed_s": self.elapsed_steps * self.hand.control_timestep,
            "is_success": False,
        }
        return obs, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.hand.reset()
        self.elapsed_steps = 0
        self.stable_steps = 0
        self._has_reset = False
        self._done = False
        rotation = self.data.xmat[self.palm_body].reshape(3, 3)
        obj = self.config["object"]
        noise = self.np_random.uniform(
            -obj["reset_position_noise_m"], obj["reset_position_noise_m"], size=3
        )
        self.data.qpos[self.object_qpos : self.object_qpos + 3] += rotation @ noise
        mujoco.mj_forward(self.model, self.data)
        initial_contacts = self.contact_reader.read(self.data)
        if (
            initial_contacts["min_object_contact_distance_m"]
            < -self.config["reset_max_initial_penetration_m"]
        ):
            raise RuntimeError("Reset spawned object with excessive penetration")
        steps = round(self.config["reset_settle_s"] / self.hand.control_timestep)
        for step in range(steps):
            alpha = min(
                1.0,
                (step + 1) * self.hand.control_timestep / self.config["reset_ramp_s"],
            )
            targets = (1 - alpha) * self.hand.home + alpha * self.grasp_targets
            self.hand.step(self.hand.targets_to_action(targets))
        mujoco.mj_forward(self.model, self.data)
        position, quaternion, _ = self._object_state()
        self.target_pose = np.concatenate((position, quaternion))
        self._last_action = self.reference_action.copy()
        self._has_reset = True
        obs, info = self._observe()
        if info["failed"]:
            self._has_reset = False
            raise RuntimeError(
                "Scripted grasp reset failed; no hidden resampling was performed"
            )
        info["reset_settle_s"] = steps * self.hand.control_timestep
        info["initial_object_penetration_m"] = initial_contacts[
            "min_object_contact_distance_m"
        ]
        return obs, info

    def step(self, action):
        if not self._has_reset or self._done:
            raise RuntimeError("Call reset() before stepping a new episode")
        action = self.hand.targets_to_action(
            self.hand.action_to_targets(action)
        ).astype(np.float32)
        self.hand.step(action)
        self.elapsed_steps += 1
        obs, info = self._observe()
        self.stable_steps = self.stable_steps + 1 if info["is_stable"] else 0
        hold = self.config["hold"]
        stable_s = self.stable_steps * self.hand.control_timestep
        success = bool(
            not info["failed"] and stable_s + 1e-9 >= hold["consecutive_stable_s"]
        )
        terminated = bool(info["failed"] or success)
        truncated = bool(
            not terminated and info["elapsed_s"] + 1e-9 >= hold["max_episode_s"]
        )
        weights = self.config["reward"]
        reward = (
            weights["stable"] * float(info["is_stable"])
            - weights["position_error"] * info["position_error_m"]
            - weights["orientation_error"] * info["orientation_error_rad"]
            - weights["action_change"]
            * float(np.mean((action - self._last_action) ** 2))
            - weights["failure"] * float(info["failed"])
        )
        self._last_action = action.copy()
        self._done = terminated or truncated
        info.update(
            is_success=success,
            stable_duration_s=stable_s,
            executed_action=action.copy(),
        )
        return obs, float(reward), terminated, truncated, info
