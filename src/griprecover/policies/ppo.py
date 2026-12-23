"""Stable-Baselines3 policy bundles with explicit observation/control contracts."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from griprecover.envs.reorient import ReorientEnv
from griprecover.evaluation.hold import run_metadata
from griprecover.robots.wuji import DEFAULT_CONFIG, ROOT


def policy_observation(observation: dict) -> np.ndarray:
    """B0 input: 53 state values then 7 target values, without contact features."""
    return np.concatenate((observation["state"], observation["target_pose"])).astype(
        np.float32
    )


class PPOObservation(gym.ObservationWrapper):
    def __init__(self, env: ReorientEnv, *, reset_seed: int | None = None) -> None:
        super().__init__(env)
        self.reset_seed = reset_seed
        self.observation_space = spaces.Box(-np.inf, np.inf, (60,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        observation, info = self.env.reset(
            seed=seed if self.reset_seed is None else self.reset_seed, options=options
        )
        return self.observation(observation), info

    def observation(self, observation):
        return policy_observation(observation)


def interface_contract(env: ReorientEnv) -> dict:
    return {
        "schema_version": 1,
        "observation": {
            "fields": ["state", "target_pose"],
            "dimensions": [53, 7],
            "dtype": "float32",
            "state_order": "q20, qvel20, object_position3, quaternion4, linear3, angular3",
            "object_frame": "fixed palm",
            "quaternion_order": "wxyz",
            "units": "radians, metres, seconds, and their rates",
            "contact_features": False,
        },
        "action": "20 absolute joint position targets normalized to [-1, 1]",
        "joint_names": list(env.hand.joint_names),
        "joint_limits_rad": np.column_stack((env.hand.lower, env.hand.upper)).tolist(),
        "control_timestep_s": env.hand.control_timestep,
        "physics_timestep_s": env.model.opt.timestep,
        "control_substeps": env.hand.substeps,
        "task_config": env.config,
        "robot_config": yaml.safe_load(DEFAULT_CONFIG.read_text()),
        "asset_manifest": json.loads(
            (ROOT / "assets/hands/wuji/source.json").read_text()
        ),
    }


def rl_metadata() -> dict:
    result = run_metadata()
    result["versions"].update(
        {n: importlib.metadata.version(n) for n in ("torch", "stable-baselines3")}
    )
    return result


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def optimizer_steps(model: PPO) -> int:
    return max(
        (
            int(state["step"].item())
            for state in model.policy.optimizer.state.values()
            if "step" in state
        ),
        default=0,
    )


def save_bundle(
    directory: Path, model: PPO, normalizer: VecNormalize, manifest: dict
) -> None:
    model.save(directory / "model.zip")
    normalizer.save(directory / "vecnormalize.pkl")
    manifest = {
        **manifest,
        "schema_version": 1,
        "num_timesteps": model.num_timesteps,
        "sb3_update_counter": model._n_updates,
        "optimizer_steps": optimizer_steps(model),
        "normalization": {
            "norm_obs": normalizer.norm_obs,
            "norm_reward": normalizer.norm_reward,
            "clip_obs": normalizer.clip_obs,
            "epsilon": normalizer.epsilon,
            "observation_count": float(normalizer.obs_rms.count),
        },
        "files": {
            name: file_digest(directory / name)
            for name in ("model.zip", "vecnormalize.pkl")
        },
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load_bundle(directory: Path, vector_env, contract: dict, *, training: bool):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["schema_version"] != 1 or manifest["interface"] != contract:
        raise ValueError("PPO bundle interface does not match the current environment")
    for name in ("model.zip", "vecnormalize.pkl"):
        if file_digest(directory / name) != manifest["files"][name]:
            raise ValueError(f"PPO bundle file does not match its manifest: {name}")
    normalizer = VecNormalize.load(directory / "vecnormalize.pkl", vector_env)
    normalizer.training = training
    if not training:
        normalizer.norm_reward = False
    model = PPO.load(directory / "model.zip", env=normalizer, device="cpu")
    return model, normalizer, manifest


class FrozenPPOPolicy:
    """Deterministic CPU inference; normalization statistics never update here."""

    def __init__(self, directory: Path, env: ReorientEnv) -> None:
        vector_env = DummyVecEnv([lambda: PPOObservation(env)])
        self.model, self.normalizer, self.manifest = load_bundle(
            Path(directory), vector_env, interface_contract(env), training=False
        )
        torch.set_num_threads(self.manifest["training_config"]["torch_threads"])
        self.model.policy.set_training_mode(False)

    def action(self, observation: dict) -> np.ndarray:
        normalized = self.normalizer.normalize_obs(policy_observation(observation))
        action, _ = self.model.predict(normalized, deterministic=True)
        return action
