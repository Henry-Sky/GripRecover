"""One thread per independent MuJoCo sampling process."""

import os
from dataclasses import dataclass
from pathlib import Path

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from griprecover.envs.hold import HoldResetError
from griprecover.envs.tasks import make_task
from griprecover.policies.ppo import PPOObservation
from griprecover.robots.wuji import ROOT
from griprecover.training.runtime import write_json


def worker_environment():
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"


class ResetAudit(PPOObservation):
    def __init__(self, env, *, failure_path, **kwargs):
        super().__init__(env, **kwargs)
        self.failure_path = failure_path

    def reset(self, *, seed=None, options=None):
        try:
            return super().reset(seed=seed, options=options)
        except HoldResetError as error:
            write_json(
                self.failure_path,
                {"seed": seed, "reason": error.reason, "details": error.details},
            )
            raise


@dataclass
class TaskWorker:
    config: dict
    directory: str
    rank: int

    def __call__(self):
        import torch

        from griprecover.worldmodels.mlp import FrozenWorldModel

        worker_environment()
        torch.set_num_threads(1)
        env = make_task(self.config)
        source = self.config.get("world_model")
        wm = FrozenWorldModel(ROOT / source) if source else None
        directory = Path(self.directory)
        wrapped = ResetAudit(
            env,
            reset_seed=self.config.get("reset_seed"),
            world_model=wm,
            failure_path=directory / f"worker_{self.rank}_reset_failure.json",
        )
        return Monitor(
            wrapped,
            str(directory / f"episodes_worker_{self.rank}"),
            info_keywords=("is_success", "failed"),
        )


def make_vector(config, directory, reference_env=None, world_model=None):
    count = config.get("num_envs", 1)
    if count == 1:
        env = reference_env if reference_env is not None else make_task(config)
        return DummyVecEnv(
            [
                lambda: Monitor(
                    PPOObservation(
                        env,
                        reset_seed=config.get("reset_seed"),
                        world_model=world_model,
                    ),
                    str(Path(directory) / "episodes"),
                    info_keywords=("is_success", "failed"),
                )
            ]
        )
    worker_environment()
    return SubprocVecEnv(
        [TaskWorker(config, str(directory), rank) for rank in range(count)],
        start_method=config.get("start_method", "forkserver"),
    )
