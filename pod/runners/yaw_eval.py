# SPDX-License-Identifier: Apache-2.0
# Adapted from in-hand-rotation-mjlab, commit 0ab03eb2244b4a1a020d94ef38a4823bb9e15ba0.
# See NOTICE for source paths and modifications.
"""Evaluate continuous-yaw PPO policies with fixed windows and reset-excluded yaw increments."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from common.task_registry import discover_tasks
from pod.runners.agent_cfg import prepare_agent_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat, wrap_to_pi

TASK = "Mjlab-B2v4-Cube-Yaw"


def load_policy(path: str, runner_factory, device: str):
    runner = runner_factory()
    runner.load(path, map_location=device)
    return runner.get_inference_policy(device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--direction", type=int, choices=(-1, 1), default=-1)
    args = ap.parse_args()
    discover_tasks()
    dev = args.device
    env_cfg = load_env_cfg(args.task, play=True)
    env_cfg.scene.num_envs = args.envs
    env_cfg.seed = args.seed
    env_cfg.episode_length_s = args.seconds + 5.0
    env = ManagerBasedRlEnv(cfg=env_cfg, device=dev)
    agent_cfg = load_rl_cfg(args.task)
    wenv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    from rsl_rl.runners import OnPolicyRunner

    policy = load_policy(
        args.policy, lambda: OnPolicyRunner(wenv, prepare_agent_cfg(agent_cfg), device=dev), dev
    )
    obs = wenv.get_observations()
    obs = obs[0] if isinstance(obs, tuple) else obs
    cube = env.scene["cube"]
    steps = int(round(args.seconds / env.step_dt))
    win = int(round(15.0 / env.step_dt))
    prev_yaw = euler_xyz_from_quat(cube.data.root_link_quat_w)[2].clone()
    yaw_sum = torch.zeros(steps, device=dev)
    drops = torch.zeros(args.envs, device=dev)
    rew_sum, terms = 0.0, {}
    t0 = time.time()
    with torch.no_grad():
        for t in range(steps):
            a = policy(obs)
            obs, r, d, _ = wenv.step(a)
            yaw = euler_xyz_from_quat(cube.data.root_link_quat_w)[2]
            dyaw = args.direction * wrap_to_pi(yaw - prev_yaw)
            d = d.bool()
            term = env.reset_terminated.bool() & d
            drops += term.float()
            dyaw = torch.where(d, torch.zeros_like(dyaw), dyaw)  # a reset is not rotation
            yaw_sum[t] = dyaw.mean()
            prev_yaw = yaw.clone()
            rew_sum += float(r.mean())
            rm = (
                env.reward_manager
            )  # _step_reward: (N, terms) reward rates (raw x weight, per second)
            for i, k in enumerate(rm._term_names):
                terms[k] = terms.get(k, 0.0) + float(rm._step_reward[:, i].mean())
    dt = env.step_dt
    rate = yaw_sum / dt
    windows = [float(rate[i : i + win].mean()) for i in range(0, steps, win)]
    res = dict(
        direction=args.direction,
        policy=args.policy,
        envs=args.envs,
        seconds=args.seconds,
        yaw_rate=float(rate.mean()),
        yaw_rate_windows=windows,
        drops_per_env_min=float(drops.sum()) / args.envs / (args.seconds / 60.0),
        share_dropped=float((drops > 0).float().mean()),
        reward_per_s=rew_sum / steps / dt,
        reward_terms_per_s={k: v / steps for k, v in terms.items()},
        eval_seconds=time.time() - t0,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(
        f"[eval_yaw] {Path(args.policy).name}: yaw {res['yaw_rate']:.3f} rad/s (15 s windows "
        f"{', '.join(f'{w:.3f}' for w in windows)}), drops/env-min {res['drops_per_env_min']:.3f}, "
        f"dropped {100 * res['share_dropped']:.1f}%, reward/s {res['reward_per_s']:.3f}"
    )


if __name__ == "__main__":
    main()
