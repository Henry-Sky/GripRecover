"""Measure multiprocess sampling with actual reference-action prediction features."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from griprecover.envs.tasks import make_task
from griprecover.policies.ppo import rl_metadata
from griprecover.robots.wuji import ROOT
from griprecover.training.ppo import initialize_actor
from griprecover.training.runtime import write_json
from griprecover.training.vector import make_vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--world-model", type=str)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/training/ppo_smoke.yaml").read_text())
    cfg.update(num_envs=args.num_envs, torch_threads=4, actor_initialization="grasp")
    if args.world_model:
        cfg["world_model"] = args.world_model
    from griprecover.worldmodels.mlp import FrozenWorldModel

    args.output.mkdir(parents=True, exist_ok=False)
    reference = make_task(cfg)
    wm = FrozenWorldModel(ROOT / args.world_model) if args.world_model else None
    torch.set_num_threads(4)
    start = time.perf_counter()
    vector = VecNormalize(
        make_vector(cfg, args.output, reference, wm), norm_reward=False
    )
    try:
        model = PPO(
            "MlpPolicy", vector, n_steps=128, batch_size=512, device="cpu", seed=17
        )
        initialize_actor(model, reference, "grasp")
        obs = vector.reset()
        startup = time.perf_counter() - start
        for _ in range(args.warmup):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _ = vector.step(action)
        start = time.perf_counter()
        for _ in range(args.steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, rewards, _, infos = vector.step(action)
            if not np.isfinite(obs).all() or not np.isfinite(rewards).all():
                raise FloatingPointError("Nonfinite benchmark output")
            if any(info["numerical_warning"] for info in infos):
                raise FloatingPointError("Numerical warning in benchmark")
        elapsed = time.perf_counter() - start
        result = {
            "complete": True,
            "metadata": rl_metadata(),
            "num_envs": args.num_envs,
            "steps_per_env": args.steps,
            "world_model_features": wm is not None,
            "startup_s": startup,
            "sampling_s": elapsed,
            "transitions": args.steps * args.num_envs,
            "transitions_per_second": args.steps * args.num_envs / elapsed,
        }
        write_json(args.output / "result.json", result)
        print(json.dumps(result, indent=2))
    finally:
        vector.close()
        reference.close()


if __name__ == "__main__":
    main()
