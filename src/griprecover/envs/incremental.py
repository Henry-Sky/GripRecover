"""The original Reorient task with an explicitly different action/observation ABI."""

import numpy as np
from gymnasium import spaces

from griprecover.envs.reorient import ReorientEnv
from griprecover.envs.reorient_shaping import relative_rotation6d
from griprecover.policies.joint_delta import (
    decode_delta,
    delta_scale,
    validate_delta_control,
)


class IncrementalReorientEnv(ReorientEnv):
    def __init__(self, config_path, *, variation="nominal", action_control):
        validate_delta_control(action_control)
        self.action_control = dict(action_control)
        super().__init__(config_path, variation=variation)
        self.observation_space = spaces.Dict(
            {
                **self.observation_space.spaces,
                "commanded_targets": spaces.Box(
                    -1.0, 1.0, shape=(20,), dtype=np.float32
                ),
                "relative_rotation6d": spaces.Box(
                    -1.0, 1.0, shape=(6,), dtype=np.float32
                ),
            }
        )
        # Neutral incremental action preserves the current command, including grasp force.
        self.reference_action = np.zeros(20, dtype=np.float32)

    def _observe(self):
        obs, info = super()._observe()
        obs["commanded_targets"] = self.hand.targets_to_action(
            self.data.ctrl[self.hand.actuator_ids]
        ).astype(np.float32)
        q = obs["state"][43:47].astype(float)
        q /= np.linalg.norm(q)
        obs["relative_rotation6d"] = np.clip(
            np.asarray(relative_rotation6d(q, self.target_pose[3:])), -1, 1
        ).astype(np.float32)
        return obs, info

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        q = self.data.qpos[self.hand.qpos_indices]
        target = self.data.ctrl[self.hand.actuator_ids].copy()
        target = np.clip(
            target,
            q - self.action_control["max_lead_rad"],
            q + self.action_control["max_lead_rad"],
        )
        self.hand.set_targets(target)
        self._last_action = self.hand.targets_to_action(target).astype(np.float32)
        observation, _ = self._observe()
        info["reset_kind"] = "full"
        return observation, info

    def step(self, action):
        if not self._has_reset or self._done:
            raise RuntimeError("Call reset() before stepping a new episode")
        requested = self.hand._vector(action)
        scale = delta_scale(self._previous_orientation_error, self.action_control)
        previous = self.data.ctrl[self.hand.actuator_ids].copy()
        targets = decode_delta(
            requested,
            previous,
            self.data.qpos[self.hand.qpos_indices],
            self.hand.lower,
            self.hand.upper,
            scale,
            self.action_control,
        )
        obs, reward, terminated, truncated, info = super().step(
            self.hand.targets_to_action(targets)
        )
        info.update(
            requested_action=requested.copy(),
            commanded_targets_rad=self.data.ctrl[self.hand.actuator_ids].copy(),
            delta_scale_rad=float(scale),
            reset_kind="full",
        )
        return obs, reward, terminated, truncated, info
