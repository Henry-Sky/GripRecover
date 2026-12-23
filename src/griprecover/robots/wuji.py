"""Pinned Wuji right-hand model and its explicit 20-channel position interface."""

from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/robots/wuji_right.yaml"


class WujiHand:
    """A fixed-base model diagnostic, not a task or learned grasping policy."""

    def __init__(
        self,
        config_path: Path = DEFAULT_CONFIG,
        *,
        configure_scene: Callable[[mujoco.MjSpec], None] | None = None,
    ) -> None:
        config = yaml.safe_load(config_path.read_text())
        source = ROOT / config["model"]
        if not source.is_file():
            raise FileNotFoundError(
                "Missing Wuji assets; run: uv run python scripts/fetch_hand_assets.py"
            )
        spec = mujoco.MjSpec.from_file(str(source))
        palm = spec.body(config["base_body"])
        palm.pos = config["base_position_m"]
        palm.quat = config["base_quaternion_wxyz"]
        spec.worldbody.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[0.5, 0.5, 0.05],
            rgba=[0.15, 0.18, 0.2, 1],
            group=2,
        )
        spec.worldbody.add_light(pos=[0.4, 0.3, 0.8], dir=[-0.4, -0.3, -0.8])
        if configure_scene is not None:
            configure_scene(spec)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.joint_names = tuple(config["joints"])
        if len(self.joint_names) != 20 or len(set(self.joint_names)) != 20:
            raise ValueError("Expected 20 unique configured joints")
        self.joint_ids = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in self.joint_names
            ]
        )
        if np.any(self.joint_ids < 0):
            raise ValueError("A configured joint is missing from the model")
        if np.any(self.model.jnt_type[self.joint_ids] != mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("Expected scalar hinge joints")
        self.actuator_ids = np.array(
            [
                mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name + "_actuator"
                )
                for name in self.joint_names
            ]
        )
        if np.any(self.actuator_ids < 0) or self.model.nu != 20:
            raise ValueError("Expected 20 named actuators")
        if not np.array_equal(
            self.model.actuator_trnid[self.actuator_ids, 0], self.joint_ids
        ) or np.any(
            self.model.actuator_trntype[self.actuator_ids] != mujoco.mjtTrn.mjTRN_JOINT
        ):
            raise ValueError("Actuators must map one-to-one to configured joints")
        if not np.allclose(self.model.actuator_gear[self.actuator_ids, 0], 1.0):
            raise ValueError("This position interface requires unit transmission gear")
        self.qpos_indices = self.model.jnt_qposadr[self.joint_ids]
        self.qvel_indices = self.model.jnt_dofadr[self.joint_ids]
        joint_limits = self.model.jnt_range[self.joint_ids]
        control_limits = self.model.actuator_ctrlrange[self.actuator_ids]
        self.lower = np.maximum(joint_limits[:, 0], control_limits[:, 0])
        self.upper = np.minimum(joint_limits[:, 1], control_limits[:, 1])
        if np.any(self.lower >= self.upper):
            raise ValueError("Joint and actuator limits have no valid intersection")
        self.home = self._vector(config["home_position_rad"])
        if np.any(self.home < self.lower) or np.any(self.home > self.upper):
            raise ValueError("Configured home pose violates joint/control limits")
        self.substeps = int(config["control_substeps"])
        if self.substeps <= 0:
            raise ValueError("control_substeps must be positive")
        self.reset()

    @staticmethod
    def _vector(values) -> np.ndarray:
        vector = np.asarray(values, dtype=float)
        if vector.shape != (20,) or not np.isfinite(vector).all():
            raise ValueError("Expected 20 finite joint values")
        return vector

    @property
    def control_timestep(self) -> float:
        return self.substeps * self.model.opt.timestep

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qpos_indices] = self.home
        self.set_targets(self.home)
        mujoco.mj_forward(self.model, self.data)

    def action_to_targets(self, action) -> np.ndarray:
        action = np.clip(self._vector(action), -1.0, 1.0)
        return self.lower + (action + 1.0) * 0.5 * (self.upper - self.lower)

    def targets_to_action(self, targets) -> np.ndarray:
        targets = np.clip(self._vector(targets), self.lower, self.upper)
        return 2.0 * (targets - self.lower) / (self.upper - self.lower) - 1.0

    def set_targets(self, targets) -> None:
        self.data.ctrl[self.actuator_ids] = np.clip(
            self._vector(targets), self.lower, self.upper
        )

    def step(self, action=None) -> None:
        """Advance physics; without an action, preserve current viewer controls."""
        if action is None:
            self.set_targets(self.data.ctrl[self.actuator_ids])
        else:
            self.set_targets(self.action_to_targets(action))
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        if (
            not np.isfinite(self.data.qpos).all()
            or not np.isfinite(self.data.qvel).all()
        ):
            raise FloatingPointError("Non-finite simulation state")

    def demo_action(self, time_seconds: float) -> np.ndarray:
        """Move one command channel at a time through a small smooth excursion."""
        channel = int(time_seconds // 2) % 20
        phase = (time_seconds % 2) / 2
        targets = self.home.copy()
        excursion = min(0.2, (self.upper[channel] - self.home[channel]) * 0.2)
        targets[channel] += excursion * np.sin(np.pi * phase) ** 2
        return self.targets_to_action(targets)
