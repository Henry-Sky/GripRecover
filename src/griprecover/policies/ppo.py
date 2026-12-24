"""Stable-Baselines3 policy bundles with explicit observation/control contracts."""

import hashlib
import importlib.metadata
import json
import shutil
from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from griprecover.envs.reorient import ReorientEnv
from griprecover.envs.reorient_shaping import task_without_rewards
from griprecover.evaluation.hold import run_metadata
from griprecover.robots.wuji import DEFAULT_CONFIG, ROOT


def policy_observation(
    observation: dict, world_model=None, reference_action=None
) -> np.ndarray:
    """B0 input: 53 state values then 7 target values, without contact features."""
    goal = observation.get("rotation_goal", observation["target_pose"])
    pieces = [observation["state"], goal]
    if "commanded_targets" in observation:
        if world_model is not None:
            raise ValueError("Incremental world-model observations are not implemented")
        pieces.append(observation["commanded_targets"])
        pieces.append(observation["relative_rotation6d"])
    if world_model is not None:
        pieces.append(world_model.features(observation["state"], reference_action))
    return np.concatenate(pieces).astype(np.float32)


class PPOObservation(gym.ObservationWrapper):
    def __init__(
        self, env: ReorientEnv, *, reset_seed: int | None = None, world_model=None
    ) -> None:
        super().__init__(env)
        self.reset_seed = reset_seed
        self.world_model = world_model
        size = 62 if "rotation_goal" in env.observation_space.spaces else 60
        size += 26 if "commanded_targets" in env.observation_space.spaces else 0
        size += 13 if world_model is not None else 0
        self.observation_space = spaces.Box(-np.inf, np.inf, (size,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        observation, info = self.env.reset(
            seed=seed if self.reset_seed is None else self.reset_seed, options=options
        )
        return self.observation(observation), info

    def observation(self, observation):
        return policy_observation(
            observation, self.world_model, self.env.reference_action
        )


def interface_contract(env: ReorientEnv, world_model=None) -> dict:
    result = {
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

    if "rotation_goal" in env.observation_space.spaces:
        result["observation"]["fields"] = ["state", "rotation_goal"]
        result["observation"]["dimensions"] = [53, 9]
    if hasattr(env, "action_control"):
        result["schema_version"] = 2
        result["observation"]["fields"].append("commanded_targets")
        result["observation"]["dimensions"].append(20)
        result["observation"]["fields"].append("relative_rotation6d")
        result["observation"]["dimensions"].append(6)
        result["action"] = (
            "20 normalized joint-target increments; executed_action records normalized absolute targets"
        )
        result["action_decoder"] = env.action_control
    if world_model is not None:
        result["prediction_features"] = {
            "dimension": 13,
            "world_model_files": world_model.fingerprint,
            "reference_action": env.reference_action.tolist(),
        }
    return result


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
    manifest = manifest.copy()
    source = manifest.pop("world_model_source", None)
    if source is not None:
        shutil.copytree(source, directory / "worldmodel", dirs_exist_ok=True)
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


def load_bundle(
    directory: Path,
    vector_env,
    contract: dict,
    *,
    training: bool,
    device="cpu",
    allow_reward_transfer=False,
):
    manifest = json.loads((directory / "manifest.json").read_text())
    source_contract = manifest["interface"]
    if allow_reward_transfer:
        if not training:
            raise ValueError("Reward transfer is only allowed for explicit training")
        source_contract, contract = deepcopy(source_contract), deepcopy(contract)
        for interface in (source_contract, contract):
            task = interface["task_config"]["reorient"]
            interface["task_config"]["reorient"] = task_without_rewards(task)
    if manifest["schema_version"] != 1 or source_contract != contract:
        raise ValueError("PPO bundle interface does not match the current environment")
    for name in ("model.zip", "vecnormalize.pkl"):
        if file_digest(directory / name) != manifest["files"][name]:
            raise ValueError(f"PPO bundle file does not match its manifest: {name}")
    normalizer = VecNormalize.load(directory / "vecnormalize.pkl", vector_env)
    normalizer.training = training
    if not training:
        normalizer.norm_reward = False
    model = PPO.load(directory / "model.zip", env=normalizer, device=device)
    return model, normalizer, manifest


class FrozenPPOPolicy:
    """Deterministic CPU inference; normalization statistics never update here."""

    def __init__(self, directory: Path, env: ReorientEnv) -> None:
        from griprecover.worldmodels.mlp import FrozenWorldModel

        wm_path = Path(directory) / "worldmodel"
        self.world_model = FrozenWorldModel(wm_path) if wm_path.is_dir() else None
        self.reference_action = env.reference_action.copy()
        vector_env = DummyVecEnv(
            [lambda: PPOObservation(env, world_model=self.world_model)]
        )
        self.model, self.normalizer, self.manifest = load_bundle(
            Path(directory),
            vector_env,
            interface_contract(env, self.world_model),
            training=False,
        )
        torch.set_num_threads(self.manifest["training_config"]["torch_threads"])
        self.model.policy.set_training_mode(False)

    def action(self, observation: dict) -> np.ndarray:
        normalized = self.normalizer.normalize_obs(
            policy_observation(observation, self.world_model, self.reference_action)
        )
        action, _ = self.model.predict(normalized, deterministic=True)
        return action
