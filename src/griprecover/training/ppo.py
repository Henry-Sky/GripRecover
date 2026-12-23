"""Small CPU PPO jobs and checkpoint continuation using the established SB3 loop."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from griprecover.envs.hold import HoldResetError
from griprecover.envs.reorient import ReorientEnv
from griprecover.policies.ppo import (
    PPOObservation,
    interface_contract,
    load_bundle,
    optimizer_steps,
    rl_metadata,
    save_bundle,
)
from griprecover.robots.wuji import ROOT


class TrainingAudit(BaseCallback):
    """Catch warnings before vector auto-reset can clear MuJoCo's counters."""

    def __init__(self):
        super().__init__()
        self.episodes = []

    def _on_step(self) -> bool:
        for key in ("rewards", "actions", "new_obs"):
            if not np.isfinite(self.locals[key]).all():
                raise FloatingPointError(f"Non-finite PPO rollout {key}")
        for info in self.locals["infos"]:
            if info["numerical_warning"]:
                raise FloatingPointError("MuJoCo numerical warning in a training step")
            if "episode" in info:
                self.episodes.append(
                    {**info["episode"], "truncated": info["TimeLimit.truncated"]}
                )
        return True


def train_ppo(
    cfg: dict,
    directory: Path,
    *,
    timesteps: int | None = None,
    resume: Path | None = None,
) -> dict:
    steps = timesteps if timesteps is not None else cfg["total_timesteps"]
    ppo = cfg["ppo"]
    if (
        cfg["schema_version"] != 1
        or cfg["seed"] < 0
        or cfg["torch_threads"] < 1
        or ppo["n_steps"] <= 1
        or ppo["batch_size"] <= 1
        or ppo["n_steps"] % ppo["batch_size"]
        or ppo["n_epochs"] < 1
        or steps <= 0
        or steps % ppo["n_steps"]
    ):
        raise ValueError("Invalid PPO budget/config; use complete single-env rollouts")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    metadata = rl_metadata()
    report = {
        "complete": False,
        "scope": "CPU integration run; no convergence or recovery claim",
        "metadata": metadata,
        "training_config": cfg,
        "requested_additional_timesteps": steps,
        "resume_from": str(resume) if resume is not None else None,
    }
    torch.set_num_threads(cfg["torch_threads"])
    env = ReorientEnv(ROOT / cfg["task_config"], variation=cfg["variation"])
    vector = DummyVecEnv(
        [
            lambda: Monitor(
                PPOObservation(env),
                str(directory / "episodes"),
                info_keywords=("is_success", "failed"),
            )
        ]
    )
    normalizer = None
    audit = TrainingAudit()
    start = time.perf_counter()
    try:
        contract = interface_contract(env)
        if resume is None:
            normalizer = VecNormalize(
                vector, gamma=ppo["gamma"], **cfg["normalization"]
            )
            model = PPO("MlpPolicy", normalizer, seed=cfg["seed"], device="cpu", **ppo)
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
            {
                "metadata": metadata,
                "interface": contract,
                "training_config": cfg,
                "resume_from": report["resume_from"],
            },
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
        report["completed_episodes"] = audit.episodes
        (directory / "training.json").write_text(json.dumps(report, indent=2) + "\n")
        (normalizer if normalizer is not None else vector).close()
