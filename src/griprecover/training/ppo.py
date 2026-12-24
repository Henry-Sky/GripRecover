"""Small CPU PPO jobs and checkpoint continuation using the established SB3 loop."""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize

from griprecover.envs.hold import HoldResetError
from griprecover.envs.reorient import ReorientEnv
from griprecover.envs.tasks import make_task
from griprecover.policies.ppo import (
    interface_contract,
    load_bundle,
    optimizer_steps,
    rl_metadata,
    save_bundle,
)
from griprecover.robots.wuji import ROOT
from griprecover.training.runtime import write_json
from griprecover.training.vector import make_vector


class TrainingAudit(BaseCallback):
    """Catch warnings before vector auto-reset can clear MuJoCo's counters."""

    def __init__(self, cfg: dict, directory: Path, manifest: dict, world_model=None):
        super().__init__()
        self.episodes = []
        self.evaluations = []
        self.cfg = cfg
        self.directory = directory
        self.manifest = manifest
        self.eval_env = make_task(cfg) if cfg.get("development_evaluation") else None
        self.clipped_values = 0
        self.action_values = 0
        self.min_error = float("inf")
        self.max_stable_s = 0.0
        self.world_model = world_model
        self.last_progress = 0.0
        self.last_checkpoint = None

    def _progress(self, force=False):
        now = time.time()
        if force or now - self.last_progress >= 5:
            write_json(
                self.directory / "progress.json",
                {
                    "updated_at": now,
                    "pid": os.getpid(),
                    "state": "training",
                    "timesteps": self.num_timesteps,
                    "num_envs": self.cfg.get("num_envs", 1),
                    "optimizer_steps": optimizer_steps(self.model),
                    "completed_episodes": len(self.episodes),
                    "last_checkpoint": self.last_checkpoint,
                },
            )
            self.last_progress = now

    def _on_training_start(self):
        self._progress(True)

    def _checkpoint(self):
        target = self.directory / "checkpoints" / f"step_{self.num_timesteps}"
        if not target.exists():
            temporary = target.with_name(
                f".step_{self.num_timesteps}.{os.getpid()}.tmp"
            )
            temporary.mkdir(parents=True, exist_ok=False)
            save_bundle(
                temporary, self.model, self.model.get_vec_normalize_env(), self.manifest
            )
            temporary.replace(target)
        self.last_checkpoint = str(target)
        self._progress(True)

    def _on_rollout_start(self) -> None:
        interval = self.cfg.get("checkpoint_every_timesteps")
        if interval and self.num_timesteps > 0 and self.num_timesteps % interval == 0:
            self._checkpoint()
        if self.eval_env is not None:
            interval = self.cfg["development_evaluation"]["every_timesteps"]
            if self.num_timesteps % interval == 0:
                self._evaluate()

    def _evaluate(self) -> None:
        from griprecover.policies.ppo import policy_observation

        if self.evaluations and self.evaluations[-1]["timesteps"] == self.num_timesteps:
            return
        env = self.eval_env
        obs, reset = env.reset(seed=self.cfg["development_evaluation"]["seed"])
        normalizer = self.model.get_vec_normalize_env()
        total_reward, max_stable = 0.0, 0.0
        minimum_error = reset["orientation_error_rad"]
        while True:
            action, _ = self.model.predict(
                normalizer.normalize_obs(
                    policy_observation(
                        obs,
                        self.world_model,
                        env.reference_action,
                    )
                ),
                deterministic=True,
            )
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            max_stable = max(max_stable, info["stable_duration_s"])
            minimum_error = min(minimum_error, info["orientation_error_rad"])
            if info["numerical_warning"]:
                raise FloatingPointError("Numerical warning in development evaluation")
            if terminated or truncated:
                break
        self._checkpoint()
        checkpoint = Path(self.last_checkpoint)
        row = {
            "timesteps": self.num_timesteps,
            "goal_seed": self.cfg["development_evaluation"]["seed"],
            "target_angle_rad": reset.get("target_angle_rad"),
            "is_success": info["is_success"],
            "failed": info["failed"],
            "truncated": truncated,
            "duration_s": info["elapsed_s"],
            "episode_reward": total_reward,
            "min_orientation_error_rad": minimum_error,
            "final_orientation_error_rad": info["orientation_error_rad"],
            "max_stable_duration_s": max_stable,
            "net_rotation_rad": info.get("net_rotation_rad"),
            "checkpoint": str(checkpoint),
        }
        self.evaluations.append(row)
        (self.directory / "development_evaluations.json").write_text(
            json.dumps(self.evaluations, indent=2) + "\n"
        )
        print(
            f"Development step={self.num_timesteps}: success={info['is_success']}, "
            f"error_deg={np.rad2deg(info['orientation_error_rad']):.3f}",
            flush=True,
        )

    def _on_training_end(self) -> None:
        if self.cfg.get("checkpoint_every_timesteps"):
            self._checkpoint()
        if self.eval_env is not None:
            self._evaluate()

    def _on_step(self) -> bool:
        for key in ("rewards", "actions", "new_obs"):
            if not np.isfinite(self.locals[key]).all():
                raise FloatingPointError(f"Non-finite PPO rollout {key}")
        self.clipped_values += int(np.count_nonzero(np.abs(self.locals["actions"]) > 1))
        self.action_values += self.locals["actions"].size
        for info in self.locals["infos"]:
            if info["numerical_warning"]:
                raise FloatingPointError("MuJoCo numerical warning in a training step")
            self.min_error = min(self.min_error, info["orientation_error_rad"])
            self.max_stable_s = max(self.max_stable_s, info["stable_duration_s"])
            if "episode" in info:
                self.episodes.append(
                    {**info["episode"], "truncated": info["TimeLimit.truncated"]}
                )
        self._progress()
        return True


def initialize_actor(model: PPO, env: ReorientEnv, mode: str) -> None:
    """Change only the initial action mean; no replay trajectory or action wrapper."""
    if mode == "default":
        return
    if mode not in ("zero", "grasp"):
        raise ValueError("Unknown actor initialization")
    targets = env.reference_action if mode == "grasp" else np.zeros(20)
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.copy_(torch.as_tensor(targets))


def train_ppo(
    cfg: dict,
    directory: Path,
    *,
    timesteps: int | None = None,
    resume: Path | None = None,
) -> dict:
    if cfg.get("backend", "mujoco_cpu") != "mujoco_cpu":
        raise ValueError("GPU checkpoints require the GPU training entry point")
    steps = timesteps if timesteps is not None else cfg["total_timesteps"]
    ppo = cfg["ppo"]
    count = cfg.get("num_envs", 1)
    rollout_size = ppo["n_steps"] * count
    initialization = cfg.get("actor_initialization", "default")
    reset_seed = cfg.get("reset_seed")
    development = cfg.get("development_evaluation")
    if (
        cfg["schema_version"] != 1
        or cfg["seed"] < 0
        or cfg["torch_threads"] < 1
        or count < 1
        or ppo["n_steps"] <= 1
        or ppo["batch_size"] <= 1
        or rollout_size % ppo["batch_size"]
        or ppo["n_epochs"] < 1
        or steps <= 0
        or steps % rollout_size
        or (cfg.get("checkpoint_every_timesteps", rollout_size) % rollout_size)
        or initialization not in ("default", "zero", "grasp")
        or (reset_seed is not None and reset_seed < 0)
        or (
            development
            and (
                development["seed"] < 0
                or development["every_timesteps"] <= 0
                or development["every_timesteps"] % rollout_size
            )
        )
    ):
        unit = "single-env" if count == 1 else "vector"
        raise ValueError(f"Invalid PPO budget/config; use complete {unit} rollouts")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    metadata = rl_metadata()
    report = {
        "complete": False,
        "scope": cfg.get(
            "scope", "CPU integration run; no convergence or recovery claim"
        ),
        "metadata": metadata,
        "training_config": cfg,
        "requested_additional_timesteps": steps,
        "resume_from": str(resume) if resume is not None else None,
    }
    torch.set_num_threads(cfg["torch_threads"])
    env = make_task(cfg)
    from griprecover.worldmodels.mlp import FrozenWorldModel

    wm_source = ROOT / cfg["world_model"] if cfg.get("world_model") else None
    world_model = FrozenWorldModel(wm_source) if wm_source else None
    vector = make_vector(cfg, directory, env, world_model)
    normalizer = None
    audit = None
    start = time.perf_counter()
    try:
        contract = interface_contract(env, world_model)
        manifest = {
            "metadata": metadata,
            "interface": contract,
            "training_config": cfg,
            "resume_from": report["resume_from"],
        }
        if wm_source is not None:
            manifest["world_model_source"] = str(wm_source)
        audit = TrainingAudit(cfg, directory, manifest, world_model)
        if resume is None:
            if cfg.get("warm_start"):
                source = ROOT / cfg["warm_start"]
                saved = json.loads((source / "manifest.json").read_text())
                comparison = json.loads(json.dumps(saved["interface"]))
                if comparison != contract and cfg.get(
                    "allow_goal_range_transfer", False
                ):
                    comparison["task_config"]["reorient"]["target"][
                        "angle_range_deg"
                    ] = contract["task_config"]["reorient"]["target"]["angle_range_deg"]
                if cfg.get("allow_reward_transfer", False):
                    source_task = comparison["task_config"]["reorient"]
                    destination_task = contract["task_config"]["reorient"]
                    for name in ("reward", "adaptive_reward"):
                        if name in destination_task:
                            source_task[name] = destination_task[name]
                        else:
                            source_task.pop(name, None)
                if comparison != contract:
                    raise ValueError(
                        "Warm-start interface differs beyond permitted goal range"
                    )
                old_model, normalizer, old_manifest = load_bundle(
                    source, vector, saved["interface"], training=True
                )
                normalizer.gamma = ppo["gamma"]
                model = PPO(
                    "MlpPolicy", normalizer, seed=cfg["seed"], device="cpu", **ppo
                )
                weights = old_model.policy.state_dict()
                current = model.policy.state_dict()
                # Distribution changes need a new noise parameter and optimizer;
                # all actor/critic weights and observation statistics are retained.
                if weights.keys() != current.keys() or any(
                    weights[k].shape != current[k].shape
                    for k in weights
                    if k != "log_std"
                ):
                    raise ValueError("Warm-start actor/critic architecture differs")
                transferred = {k: v for k, v in weights.items() if k != "log_std"}
                model.policy.load_state_dict(transferred, strict=False)
                report["warm_start"] = {
                    "source": str(source),
                    "previous_steps": old_manifest["num_timesteps"],
                    "files": old_manifest["files"],
                    "optimizer": "new; exploration distribution changed",
                    "transferred_tensors": len(transferred),
                    "source_interface": saved["interface"],
                }
                manifest["warm_start"] = report["warm_start"]
                del old_model
            else:
                normalizer = VecNormalize(
                    vector, gamma=ppo["gamma"], **cfg["normalization"]
                )
                model = PPO(
                    "MlpPolicy", normalizer, seed=cfg["seed"], device="cpu", **ppo
                )
                initialize_actor(model, env, initialization)
        else:
            model, normalizer, previous = load_bundle(
                Path(resume), vector, contract, training=True
            )
            if previous["training_config"] != cfg:
                raise ValueError("Resume training config differs from the saved config")
            # Continue weights, optimizer, step count and normalization; start a new
            # episode and RNG stream. This is not bitwise simulator/RNG restoration.
            model.set_random_seed(cfg["seed"])
        model.set_logger(configure(str(directory), ["stdout", "csv"]))
        before = {k: v.detach().clone() for k, v in model.policy.state_dict().items()}
        previous_steps, previous_updates = model.num_timesteps, model._n_updates
        previous_optimizer_steps = optimizer_steps(model)
        model.learn(
            total_timesteps=steps, reset_num_timesteps=resume is None, callback=audit
        )
        if any(not torch.isfinite(v).all() for v in model.policy.state_dict().values()):
            raise FloatingPointError("Non-finite PPO parameters")
        changed = sum(
            not torch.equal(before[k], v) for k, v in model.policy.state_dict().items()
        )
        if not changed or model.num_timesteps != previous_steps + steps:
            raise AssertionError("PPO did not perform the requested learning updates")
        save_bundle(
            directory,
            model,
            normalizer,
            manifest,
        )
        report.update(
            complete=True,
            previous_timesteps=previous_steps,
            num_timesteps=model.num_timesteps,
            previous_sb3_update_counter=previous_updates,
            sb3_update_counter=model._n_updates,
            previous_optimizer_steps=previous_optimizer_steps,
            optimizer_steps=optimizer_steps(model),
            changed_parameter_tensors=changed,
            num_envs=count,
            rollout_size=rollout_size,
            action_clipped_fraction=audit.clipped_values / audit.action_values,
            min_training_orientation_error_rad=audit.min_error,
            max_training_stable_duration_s=audit.max_stable_s,
            mujoco_warning_counts=env.data.warning.number.tolist(),
            final_train_metrics={
                key: float(value) if np.isfinite(value) else None
                for key, value in model.logger.name_to_value.items()
                if key.startswith("train/")
            },
        )
        if any(env.data.warning.number):
            raise FloatingPointError("MuJoCo numerical warnings during training")
        return report
    except Exception as error:
        report.update(complete=False, error_type=type(error).__name__, error=str(error))
        if isinstance(error, HoldResetError):
            report["reset_failure"] = {"reason": error.reason, "details": error.details}
        raise
    finally:
        report["wall_time_s"] = time.perf_counter() - start
        report["completed_episodes"] = audit.episodes if audit is not None else []
        report["development_evaluations"] = (
            audit.evaluations if audit is not None else []
        )
        if audit is not None and audit.eval_env is not None:
            audit.eval_env.close()
        (directory / "training.json").write_text(json.dumps(report, indent=2) + "\n")
        (normalizer if normalizer is not None else vector).close()
        env.close()
        write_json(
            directory / "progress.json",
            {
                "updated_at": time.time(),
                "state": "completed" if report["complete"] else "failed",
                "timesteps": report.get("num_timesteps"),
                "pid": os.getpid(),
            },
        )
