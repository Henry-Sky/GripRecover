"""Replay one offline-searched joint trajectory, without changing object state."""

from pathlib import Path

import numpy as np
import yaml

from griprecover.envs.reorient import ReorientEnv
from griprecover.robots.wuji import ROOT

DEFAULT_REPLAY = ROOT / "configs/controllers/reorient_seed0.yaml"


class ReorientReplay:
    """A ramp to constant joint targets for one specific reset and goal."""

    def __init__(
        self, env: ReorientEnv, *, seed: int, config_path: Path = DEFAULT_REPLAY
    ) -> None:
        cfg = yaml.safe_load(Path(config_path).read_text())
        if cfg["schema_version"] != 1:
            raise ValueError("Unsupported replay configuration schema")
        if not env._has_reset or env.elapsed_steps != 0:
            raise ValueError("Replay requires a freshly reset environment")
        if seed != cfg["seed"] or env.variation != cfg["variation"]:
            raise ValueError("Replay supports only its configured seed and variation")
        if not np.isclose(
            env.target_angle_rad, cfg["target_angle_rad"], atol=1e-12, rtol=0
        ):
            raise ValueError("Replay goal angle does not match the configured example")
        if not np.allclose(
            env.target_axis, cfg["target_axis_palm"], atol=1e-12, rtol=0
        ):
            raise ValueError("Replay goal axis does not match the configured example")
        self.ramp_s = float(cfg["ramp_s"])
        if not np.isfinite(self.ramp_s) or self.ramp_s <= 0:
            raise ValueError("Replay ramp duration must be finite and positive")
        self.hand = env.hand
        targets = cfg["joint_targets_rad"]
        if set(targets) != set(self.hand.joint_names):
            raise ValueError("Replay joint names do not match the hand")
        self.targets = self.hand._vector([targets[n] for n in self.hand.joint_names])
        if np.any(self.targets < self.hand.lower) or np.any(
            self.targets > self.hand.upper
        ):
            raise ValueError("Replay targets exceed joint/control limits")
        self.start_targets = env.grasp_targets.copy()
        self.config = cfg

    def action(self, elapsed_steps: int) -> np.ndarray:
        if elapsed_steps < 0:
            raise ValueError("elapsed_steps must be non-negative")
        alpha = min(1.0, (elapsed_steps + 1) * self.hand.control_timestep / self.ramp_s)
        return self.hand.targets_to_action(
            self.start_targets + alpha * (self.targets - self.start_targets)
        )
