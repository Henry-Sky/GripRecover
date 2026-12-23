"""CPU Hold task with free primitive objects and explicit grasp/reset profiles."""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import yaml
from gymnasium import spaces

from griprecover.contacts.features import ObjectContacts
from griprecover.envs.orientation import orientation_metrics
from griprecover.robots.wuji import ROOT, WujiHand

DEFAULT_CONFIG = ROOT / "configs/tasks/hold.yaml"
OBJECT_NAMES = ("cube", "cylinder", "sphere")


class HoldResetError(RuntimeError):
    """A measured initialization failure, distinct from a coding/runtime error."""

    def __init__(self, reason: str, details: dict) -> None:
        super().__init__(f"Hold reset failed: {reason}; no hidden resampling")
        self.reason = reason
        self.details = details


class HoldEnv(gym.Env):
    """Simulator-state observations; a position-hold controller is the first baseline."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config_path: Path = DEFAULT_CONFIG,
        *,
        object_name: str | None = None,
        variation: str = "nominal",
    ) -> None:
        self.config = yaml.safe_load(Path(config_path).read_text())
        if self.config["schema_version"] != 2:
            raise ValueError("Unsupported Hold configuration schema")
        self.object_name = object_name or self.config["object_preset"]
        if self.object_name not in OBJECT_NAMES:
            raise ValueError(f"Unknown object preset: {self.object_name}")
        if variation not in self.config["reset_variations"]:
            raise ValueError(f"Unknown reset variation: {variation}")
        self.variation = variation
        self.variation_config = self.config["reset_variations"][variation]
        object_path = ROOT / "configs/objects" / f"{self.object_name}.yaml"
        grasp_path = ROOT / self.config["grasp_profiles"][self.object_name]
        self.config["object"] = yaml.safe_load(object_path.read_text())
        self.config["grasp"] = yaml.safe_load(grasp_path.read_text())
        self.config["object_preset"] = self.object_name
        self.config["active_variation"] = variation
        self._validate_config()
        self.hand = WujiHand(configure_scene=self._configure_scene)
        self.model, self.data = self.hand.model, self.hand.data
        self.object_body = self.model.body("object").id
        self.object_qpos = int(self.model.joint("object_free").qposadr[0])
        self.palm_body = self.model.body("right_palm_link").id
        self.contact_reader = ObjectContacts(
            self.model, self.config["contact_force_threshold_n"]
        )
        self.grasp_targets = self.hand._vector(self.config["grasp"]["position_rad"])
        if np.any(self.grasp_targets < self.hand.lower) or np.any(
            self.grasp_targets > self.hand.upper
        ):
            raise ValueError("Grasp targets violate the robot control limits")
        self.reference_action = self.hand.targets_to_action(self.grasp_targets).astype(
            np.float32
        )
        self._nominal_mass = float(self.model.body_mass[self.object_body])
        self._nominal_inertia = self.model.body_inertia[self.object_body].copy()
        self._object_geom = self.model.geom("object_geom").id
        self._nominal_friction = self.model.geom_friction[self._object_geom].copy()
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

    def _validate_config(self) -> None:
        obj, variation = self.config["object"], self.variation_config
        dimensions = {"box": 3, "cylinder": 2, "sphere": 1}
        if (
            obj["shape"] not in dimensions
            or len(obj["size_m"]) != dimensions[obj["shape"]]
        ):
            raise ValueError("Object shape/size dimensions do not match")
        if (
            not np.isfinite(obj["size_m"]).all()
            or min(obj["size_m"]) <= 0
            or obj["mass_kg"] <= 0
        ):
            raise ValueError("Object size and mass must be positive")
        if obj["orientation_metric"] not in ("full", "axis", "none"):
            raise ValueError("Unknown object orientation metric")
        if variation["position_noise_m"] < 0 or variation["orientation_noise_rad"] < 0:
            raise ValueError("Reset noise bounds must be non-negative")
        for name in ("mass_scale", "sliding_friction_scale"):
            bounds = variation[name]
            if (
                len(bounds) != 2
                or not np.isfinite(bounds).all()
                or not 0 < bounds[0] <= bounds[1]
            ):
                raise ValueError(f"Invalid positive range: {name}")
        if not 0 < self.config["reset_ramp_s"] <= self.config["reset_settle_s"]:
            raise ValueError(
                "Reset ramp and settling durations must be positive and ordered"
            )

    def _configure_scene(self, spec: mujoco.MjSpec) -> None:
        palm = spec.body("right_palm_link")
        palm.pos = self.config["base_position_m"]
        palm.quat = self.config["base_quaternion_wxyz"]
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, np.asarray(palm.quat))
        position = np.asarray(palm.pos) + rotation.reshape(3, 3) @ np.asarray(
            self.config["grasp"]["initial_position_palm_m"]
        )
        body = spec.worldbody.add_body(
            name="object",
            pos=position,
            quat=self.config["grasp"]["initial_quaternion_world_wxyz"],
        )
        body.add_freejoint(name="object_free")
        obj = self.config["object"]
        body.add_geom(
            name="object_geom",
            type={
                "box": mujoco.mjtGeom.mjGEOM_BOX,
                "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
                "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
            }[obj["shape"]],
            size=obj["size_m"],
            mass=obj["mass_kg"],
            friction=obj["friction"],
            priority=obj["contact_material_priority"],
            rgba=obj["rgba"],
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
        angle, stability_angular_speed = orientation_metrics(
            quaternion,
            self.target_pose[3:],
            velocity[3:],
            self.config["object"]["orientation_metric"],
        )
        hold = self.config["hold"]
        position_error = float(np.linalg.norm(position - self.target_pose[:3]))
        failure_reason = None
        if self.data.warning.number.any():
            failure_reason = "numerical_warning"
        elif contacts["floor_contact"]:
            failure_reason = "floor_contact"
        elif self.data.xpos[self.object_body, 2] < hold["drop_height_world_m"]:
            failure_reason = "drop_height"
        elif np.linalg.norm(position) > hold["recoverable_radius_m"]:
            failure_reason = "out_of_region"
        failed = failure_reason is not None
        contact_fingers = int(np.count_nonzero(contacts["mask"][:5]))
        linear_speed = float(np.linalg.norm(velocity[:3]))
        angular_speed = float(np.linalg.norm(velocity[3:]))
        stable = bool(
            not failed
            and position_error <= hold["position_tolerance_m"]
            and angle <= hold["orientation_tolerance_rad"]
            and linear_speed <= hold["linear_speed_tolerance_m_s"]
            and stability_angular_speed <= hold["angular_speed_tolerance_rad_s"]
            and contact_fingers >= hold["required_contact_fingers"]
        )
        info = {
            "position_error_m": position_error,
            "orientation_error_rad": float(angle),
            "linear_speed_m_s": linear_speed,
            "angular_speed_rad_s": angular_speed,
            "stability_angular_speed_rad_s": stability_angular_speed,
            "contact_fingers": contact_fingers,
            "contacts": contacts,
            "is_stable": stable,
            "failed": failed,
            "failure_reason": failure_reason,
            "elapsed_s": self.elapsed_steps * self.hand.control_timestep,
            "is_success": False,
            "object_name": self.object_name,
            "variation": self.variation,
            "numerical_warning": bool(self.data.warning.number.any()),
        }
        return obs, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.elapsed_steps = 0
        self.stable_steps = 0
        self._has_reset = False
        self._done = False
        variation = self.variation_config
        noise = self.np_random.uniform(
            -variation["position_noise_m"], variation["position_noise_m"], size=3
        )
        delta_quaternion = np.array([1.0, 0.0, 0.0, 0.0])
        if variation["orientation_noise_rad"] > 0:
            axis = self.np_random.normal(size=3)
            axis /= max(np.linalg.norm(axis), 1e-12)
            angle = self.np_random.uniform(
                -variation["orientation_noise_rad"], variation["orientation_noise_rad"]
            )
            mujoco.mju_axisAngle2Quat(delta_quaternion, axis, angle)

        def sample_range(bounds):
            return float(
                bounds[0] if bounds[0] == bounds[1] else self.np_random.uniform(*bounds)
            )

        mass_scale = sample_range(variation["mass_scale"])
        friction_scale = sample_range(variation["sliding_friction_scale"])
        self.model.body_mass[self.object_body] = self._nominal_mass * mass_scale
        self.model.body_inertia[self.object_body] = self._nominal_inertia * mass_scale
        self.model.geom_friction[self._object_geom] = self._nominal_friction
        self.model.geom_friction[self._object_geom, 0] *= friction_scale
        mujoco.mj_setConst(self.model, self.data)
        self.hand.reset()
        rotation = self.data.xmat[self.palm_body].reshape(3, 3)
        self.data.qpos[self.object_qpos : self.object_qpos + 3] += rotation @ noise
        initial_quaternion = self.data.qpos[
            self.object_qpos + 3 : self.object_qpos + 7
        ].copy()
        mujoco.mju_mulQuat(
            self.data.qpos[self.object_qpos + 3 : self.object_qpos + 7],
            initial_quaternion,
            delta_quaternion,
        )
        self.reset_parameters = {
            "position_offset_palm_m": noise.tolist(),
            "orientation_delta_local_wxyz": delta_quaternion.tolist(),
            "mass_kg": float(self.model.body_mass[self.object_body]),
            "friction": self.model.geom_friction[self._object_geom].tolist(),
        }
        mujoco.mj_forward(self.model, self.data)
        initial_contacts = self.contact_reader.read(self.data)
        if (
            initial_contacts["min_object_contact_distance_m"]
            < -self.config["reset_max_initial_penetration_m"]
        ):
            raise HoldResetError(
                "initial_penetration",
                {
                    **self.reset_parameters,
                    "min_contact_distance_m": initial_contacts[
                        "min_object_contact_distance_m"
                    ],
                },
            )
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
        if info["failed"] or not info["is_stable"]:
            self._has_reset = False
            raise HoldResetError(
                "settling_failure" if info["failed"] else "unstable_grasp",
                {
                    **self.reset_parameters,
                    "contact_fingers": info["contact_fingers"],
                    "linear_speed_m_s": info["linear_speed_m_s"],
                    "stability_angular_speed_rad_s": info[
                        "stability_angular_speed_rad_s"
                    ],
                    "numerical_warning": info["numerical_warning"],
                },
            )
        info["reset_settle_s"] = steps * self.hand.control_timestep
        info["initial_object_penetration_m"] = initial_contacts[
            "min_object_contact_distance_m"
        ]
        info["reset_parameters"] = self.reset_parameters.copy()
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
