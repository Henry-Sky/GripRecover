"""Continue a portable SB3 policy with MJWarp physics and GPU-resident PPO."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from griprecover.backends.warp_reorient import WarpReorientBatch
from griprecover.policies.ppo import (
    PPOObservation,
    interface_contract,
    load_bundle,
    optimizer_steps,
    rl_metadata,
    save_bundle,
)
from griprecover.robots.wuji import ROOT
from griprecover.training.gpu_ppo import RunningObservation, advantages, optimize
from griprecover.training.precision import checkpoint_due, rank, summarize
from griprecover.training.runtime import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-rollouts", type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    device = cfg["device"]
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    torch.cuda.set_device(device)
    free, total = torch.cuda.mem_get_info()
    baseline_used = total - free
    started = time.time()
    progress = {"state": "initializing", "updated_at": started, "pid": os.getpid()}
    write_json(args.output / "progress.json", progress)
    env = WarpReorientBatch(
        cfg,
        cfg["reset_bank"],
        cfg["num_envs"],
        device=device,
        contacts=cfg["contacts_per_world"],
        constraints=cfg["constraints_per_world"],
    )
    stub = DummyVecEnv([lambda: PPOObservation(env.reference)])
    source = args.resume or (
        Path(cfg["source_checkpoint"]) if cfg.get("source_checkpoint") else None
    )
    contract = interface_contract(env.reference)
    if source is not None:
        model, normalizer, saved = load_bundle(
            source,
            stub,
            contract,
            training=True,
            device=device,
            allow_reward_transfer=cfg.get("allow_reward_transfer", False),
        )
    else:
        if cfg["new_policy"]["activation"] != "elu":
            raise ValueError("Unsupported fresh-policy activation")
        architecture = cfg["new_policy"]["net_arch"]
        policy_options = {
            "net_arch": architecture,
            "activation_fn": torch.nn.ELU,
            "log_std_init": float(np.log(cfg["new_policy"]["initial_std"])),
        }
        normalizer = VecNormalize(stub, norm_obs=True, norm_reward=False)
        model = PPO(
            "MlpPolicy",
            normalizer,
            device=device,
            seed=cfg["seed"],
            use_sde=False,
            policy_kwargs=policy_options,
            **{
                k: cfg[k]
                for k in (
                    "n_steps",
                    "batch_size",
                    "n_epochs",
                    "learning_rate",
                    "gamma",
                    "gae_lambda",
                    "clip_range",
                    "ent_coef",
                    "vf_coef",
                    "max_grad_norm",
                    "target_kl",
                )
            },
        )
        saved = {
            "interface": contract,
            "training_config": {
                "schema_version": 1,
                "torch_threads": 4,
                "seed": cfg["seed"],
                "ppo": {"policy_kwargs": {"net_arch": architecture}, "use_sde": False},
            },
        }
    original_steps = model.num_timesteps
    env.training_step = original_steps
    if env.curriculum:
        env.reset(torch.ones(cfg["num_envs"], device=device, dtype=torch.bool))
    obs_stats = RunningObservation(normalizer, device)
    model.n_envs, model.n_steps = cfg["num_envs"], cfg["n_steps"]
    model.batch_size, model.n_epochs = cfg["batch_size"], cfg["n_epochs"]
    model.target_kl = cfg["target_kl"]
    for group in model.policy.optimizer.param_groups:
        if not cfg.get("adaptive_kl") or source is None:
            group["lr"] = cfg["learning_rate"]
    training_config = {
        **saved["training_config"],
        "num_envs": cfg["num_envs"],
        "backend": "mujoco_warp",
        "gpu_config": cfg,
        "task": cfg["task"],
        "task_config": cfg["task_config"],
        "variation": cfg["variation"],
    }
    if cfg.get("action_control"):
        training_config["action_control"] = cfg["action_control"]
    training_config["ppo"] = {
        **saved["training_config"]["ppo"],
        **{
            key: cfg[key]
            for key in (
                "n_steps",
                "batch_size",
                "n_epochs",
                "learning_rate",
                "gamma",
                "gae_lambda",
                "clip_range",
                "ent_coef",
                "vf_coef",
                "max_grad_norm",
                "target_kl",
                "sde_sample_freq",
            )
        },
    }
    for key in ("warm_start", "allow_goal_range_transfer", "allow_reward_transfer"):
        training_config.pop(key, None)
    manifest = {
        "metadata": rl_metadata(),
        "interface": contract,
        "training_config": training_config,
        "migration": {
            "source": str(source) if source else None,
            "fresh_policy": source is None,
            "source_steps": original_steps,
            "physics": "MuJoCo Warp float32; new simulator episodes, not exact simulation/RNG continuation",
            "reset_bank": env.bank_manifest,
            "rollout_storage": "CUDA",
            "optimizer_storage": "CUDA",
            "reward_transfer": saved["interface"] != contract,
            "source_interface_sha256": hashlib.sha256(
                json.dumps(saved["interface"], sort_keys=True).encode()
            ).hexdigest(),
        },
    }
    shape = (cfg["n_steps"], cfg["num_envs"])
    observation_size = stub.observation_space.shape[0]
    obs_buf = torch.empty((*shape, observation_size), device=device)
    action_buf = torch.empty((*shape, 20), device=device)
    reward_buf, value_buf, logp_buf = [
        torch.empty(shape, device=device) for _ in range(3)
    ]
    done_buf = torch.empty(shape, device=device, dtype=torch.bool)
    task_metrics = torch.empty((*shape, 3), device=device)
    episode_metrics = torch.zeros((cfg["num_envs"], 6), device=device)
    episode_metrics[:, 3] = torch.inf
    observation, _ = env.observe()
    observation = obs_stats.normalize(observation, update=True)
    completed_episodes = 0
    successes = 0
    last_heartbeat = 0
    wall_start = time.time()
    last_checkpoint = None

    def save():
        nonlocal last_checkpoint
        target = args.output / "checkpoints" / f"step_{model.num_timesteps}"
        if not target.exists():
            temporary = target.with_name(
                f".step_{model.num_timesteps}.{os.getpid()}.tmp"
            )
            temporary.mkdir(parents=True, exist_ok=False)
            obs_stats.export(normalizer)
            save_bundle(temporary, model, normalizer, manifest)
            temporary.replace(target)
        last_checkpoint = str(target)
        return target

    save()
    write_json(args.output / "migration.json", manifest["migration"])
    rollout = 0
    successes_by_start = {"full": 0, "near": 0}
    episodes_by_start = {"full": 0, "near": 0}
    if cfg.get("reset_mix") is not None:
        successes_by_start["stalled"] = episodes_by_start["stalled"] = 0
    evaluation_process = None
    evaluation_path = None
    pending_evaluations = deque()
    evaluation_config = args.output / "development.yaml"
    evaluation_config.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "controllers": ["fixed", "ppo"],
                "seeds": cfg["evaluation_seeds"],
                "deterministic": True,
            }
        )
    )

    def poll_evaluation():
        nonlocal evaluation_process, evaluation_path
        if evaluation_process is not None and evaluation_process.poll() is not None:
            if evaluation_process.returncode:
                raise RuntimeError("CPU checkpoint development replay failed")
            evaluated = json.loads(evaluation_path.read_text())
            episodes = [x for x in evaluated["episodes"] if x["controller"] == "ppo"]
            progress["latest_evaluation"] = {
                "checkpoint": evaluated["bundle"],
                "summary": evaluated["summary"],
                "mean_final_error_deg_initialized": float(
                    np.mean(
                        [
                            np.rad2deg(x["final_orientation_error_rad"])
                            for x in episodes
                            if x["reset_valid"]
                        ]
                    )
                )
                if any(x["reset_valid"] for x in episodes)
                else None,
            }
            if cfg.get("evaluation_directions"):
                item = summarize(
                    evaluated, cfg["evaluation_seeds"], cfg["evaluation_directions"]
                )
                progress["latest_evaluation"]["metrics"] = item
                best_path = args.output / "best-checkpoint.json"
                previous = (
                    json.loads(best_path.read_text()) if best_path.exists() else None
                )
                if previous is None or rank(item) > rank(previous):
                    write_json(best_path, item)
            evaluation_process = None
        if evaluation_process is None and pending_evaluations:
            checkpoint = pending_evaluations.popleft()
            evaluation_path = args.output / f"development-{checkpoint.name}.json"
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = ""
            with (args.output / f"development-{checkpoint.name}.log").open(
                "w"
            ) as stream:
                evaluation_process = subprocess.Popen(
                    [
                        str(ROOT / ".venv/bin/python"),
                        "scripts/evaluate_ppo.py",
                        "--checkpoint",
                        str(checkpoint),
                        "--config",
                        str(evaluation_config),
                        "--output",
                        str(evaluation_path),
                    ],
                    cwd=ROOT,
                    env=environment,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )

    try:
        while model.num_timesteps < cfg["target_global_timesteps"]:
            shaping_sums = torch.zeros(7, device=device)
            support_sums = torch.zeros(3, device=device)
            clipped_action_sum = torch.zeros((), device=device)
            model.policy.set_training_mode(False)
            if model.use_sde:
                model.policy.reset_noise(cfg["num_envs"])
            for step in range(cfg["n_steps"]):
                if (args.output.parent.parent / "stop.request").exists():
                    raise InterruptedError("stop_requested")
                if time.time() - started > cfg["max_wall_s"]:
                    raise TimeoutError("GPU training wall budget exceeded")
                if model.use_sde and step % cfg["sde_sample_freq"] == 0:
                    model.policy.reset_noise(cfg["num_envs"])
                with torch.no_grad():
                    actions, values, logp = model.policy(observation)
                    clipped_action_sum += (actions.abs() >= 1).float().mean()
                    obs_buf[step], action_buf[step] = observation, actions
                    value_buf[step], logp_buf[step] = values.flatten(), logp
                    env.training_step = model.num_timesteps
                    raw_obs, rewards, terminated, truncated, info = env.step(actions)
                    task_metrics[step, :, 0] = info["position_error"]
                    task_metrics[step, :, 1] = info["contact_fingers"]
                    task_metrics[step, :, 2] = info["error"]
                    episode_metrics[:, 0] += info["position_error"]
                    episode_metrics[:, 1] = torch.maximum(
                        episode_metrics[:, 1], info["position_error"]
                    )
                    episode_metrics[:, 2] += (info["contact_fingers"] < 2).float()
                    episode_metrics[:, 3] = torch.minimum(
                        episode_metrics[:, 3], info["error"]
                    )
                    episode_metrics[:, 4] = torch.maximum(
                        episode_metrics[:, 4], info["stable_duration_s"]
                    )
                    episode_metrics[:, 5] += (info["error"] <= np.deg2rad(3)).float()
                    if "object_contact" in info["reward_terms"]:
                        support_sums += torch.stack(
                            [
                                info["reward_terms"][key].mean()
                                for key in (
                                    "object_contact",
                                    "contact_deficit",
                                    "object_displacement",
                                )
                            ]
                        )
                    if "tilt_rad" in info:
                        shaping_sums += torch.stack(
                            [
                                info["interfinger_normal_force_n"].mean(),
                                info["tilt_rad"].mean() * (180 / np.pi),
                                info["tilt_speed_sq"].sqrt().mean(),
                                *[
                                    info["reward_terms"][key].mean()
                                    for key in (
                                        "interfinger_collision",
                                        "tilt",
                                        "tilt_speed",
                                        "level_near_goal",
                                    )
                                ],
                            ]
                        )
                    observation = obs_stats.normalize(raw_obs, update=True)
                    terminal_values = model.policy.predict_values(
                        obs_stats.normalize(info["terminal_observation"])
                    ).flatten()
                    reward_buf[step] = (
                        rewards + cfg["gamma"] * terminal_values * truncated
                    )
                    done_buf[step] = terminated | truncated
                    mask = terminated | truncated
                    if bool(mask.any()):
                        ids = mask.nonzero().flatten().cpu().tolist()
                        records = [
                            {
                                "global_step": model.num_timesteps,
                                "world": i,
                                "reset_kind": ("full", "near", "stalled")[
                                    int(info["reset_kinds"][i])
                                ],
                                "bank_index": int(info["bank_ids"][i]),
                                "seed": int(env.bank_seeds[int(info["bank_ids"][i])]),
                                "target_direction": int(
                                    env.bank_directions[int(info["bank_ids"][i])]
                                )
                                if env.bank_directions is not None
                                else None,
                                "is_success": bool(info["success"][i]),
                                "failed": bool(info["failed"][i]),
                                "truncated": bool(truncated[i]),
                                "length": int(info["episode_length"][i]),
                                "reward": float(info["episode_return"][i]),
                                "final_error_deg": float(
                                    info["error"][i] * 180 / np.pi
                                ),
                                "minimum_error_deg": float(
                                    episode_metrics[i, 3] * 180 / np.pi
                                ),
                                "max_stable_duration_s": float(episode_metrics[i, 4]),
                                "steps_within_3deg": int(episode_metrics[i, 5]),
                                "mean_displacement_m": float(
                                    episode_metrics[i, 0] / info["episode_length"][i]
                                ),
                                "max_displacement_m": float(episode_metrics[i, 1]),
                                "fraction_under_2_contacts": float(
                                    episode_metrics[i, 2] / info["episode_length"][i]
                                ),
                                "final_contact_fingers": int(
                                    info["contact_fingers"][i]
                                ),
                            }
                            for i in ids
                        ]
                        with (args.output / "episodes.jsonl").open("a") as stream:
                            for record in records:
                                stream.write(json.dumps(record) + "\n")
                        completed_episodes += len(records)
                        successes += sum(x["is_success"] for x in records)
                        for record in records:
                            episodes_by_start[record["reset_kind"]] += 1
                            successes_by_start[record["reset_kind"]] += int(
                                record["is_success"]
                            )
                        episode_metrics[mask] = 0
                        episode_metrics[mask, 3] = torch.inf
                model.num_timesteps += cfg["num_envs"]
                if time.time() - last_heartbeat >= 5:
                    free, total = torch.cuda.mem_get_info()
                    used_growth = max(0, total - free - baseline_used)
                    if (
                        used_growth > cfg["max_gpu_allocated_gib"] * 1024**3
                        or free < 8 * 1024**3
                    ):
                        raise MemoryError("GPU memory protection threshold")
                    progress.update(
                        state="training",
                        updated_at=time.time(),
                        timesteps=model.num_timesteps,
                        target_timesteps=cfg["target_global_timesteps"],
                        num_envs=cfg["num_envs"],
                        completed_episodes=completed_episodes,
                        training_successes=successes,
                        training_episodes_by_start=episodes_by_start,
                        training_successes_by_start=successes_by_start,
                        near_reset_probability=env.near_probability(),
                        transitions_per_second=(model.num_timesteps - original_steps)
                        / max(time.time() - wall_start, 0.001),
                        torch_gpu_allocated_bytes=torch.cuda.memory_allocated(),
                        total_gpu_used_growth_bytes=used_growth,
                        gpu_free_bytes=free,
                        last_checkpoint=last_checkpoint,
                    )
                    write_json(args.output / "progress.json", progress)
                    last_heartbeat = time.time()
            with torch.no_grad():
                last_values = model.policy.predict_values(observation).flatten()
                adv, returns = advantages(
                    reward_buf,
                    value_buf,
                    done_buf,
                    last_values,
                    cfg["gamma"],
                    cfg["gae_lambda"],
                )
            metrics = optimize(
                model, (obs_buf, action_buf, logp_buf, value_buf, adv, returns), cfg
            )
            rollout += 1
            if any(
                not bool(torch.isfinite(v).all()) for v in model.policy.parameters()
            ):
                raise FloatingPointError("Nonfinite GPU PPO parameters")
            if checkpoint_due(
                model.num_timesteps,
                int(Path(last_checkpoint).name.split("_")[-1]),
                cfg["checkpoint_every_timesteps"],
            ):
                if len(pending_evaluations) >= 8:
                    raise RuntimeError(
                        "Development evaluator cannot keep up; bounded backlog exceeded"
                    )
                pending_evaluations.append(save())
            poll_evaluation()
            record = {
                "rollout": rollout,
                "timesteps": model.num_timesteps,
                "optimizer_steps": optimizer_steps(model),
                "update_diagnostics": model._gpu_update_diagnostics,
                "clipped_policy_action_fraction": float(
                    clipped_action_sum / cfg["n_steps"]
                ),
                "near_reset_probability": env.near_probability(),
                "task_metrics_scope": "All sampled start types; canonical performance uses full-start CPU evaluation",
                "policy_std_range": [
                    float(model.policy.log_std.detach().exp().min()),
                    float(model.policy.log_std.detach().exp().max()),
                ],
                "metrics_policy_value_kl": metrics,
                "fps": (model.num_timesteps - original_steps)
                / (time.time() - wall_start),
                "task_metrics": {
                    "mean_displacement_mm": float(task_metrics[:, :, 0].mean() * 1000),
                    "p95_displacement_mm": float(
                        torch.quantile(task_metrics[:, :, 0], 0.95) * 1000
                    ),
                    "fraction_beyond_20mm": float(
                        (task_metrics[:, :, 0] > 0.02).float().mean()
                    ),
                    "mean_contact_fingers": float(task_metrics[:, :, 1].mean()),
                    "fraction_under_2_contacts": float(
                        (task_metrics[:, :, 1] < 2).float().mean()
                    ),
                    "fraction_within_3deg": float(
                        (task_metrics[:, :, 2] <= np.deg2rad(3)).float().mean()
                    ),
                    "fraction_within_5deg": float(
                        (task_metrics[:, :, 2] <= np.deg2rad(5)).float().mean()
                    ),
                    "support_reward_means": dict(
                        zip(
                            (
                                "object_contact",
                                "contact_deficit",
                                "object_displacement",
                            ),
                            (support_sums / cfg["n_steps"]).cpu().tolist(),
                            strict=True,
                        )
                    ),
                },
            }
            if env.task.get("reward_shaping"):
                record["shaping_means"] = dict(
                    zip(
                        (
                            "interfinger_normal_force_n",
                            "tilt_deg",
                            "tilt_speed_rad_s",
                            "collision_reward",
                            "tilt_reward",
                            "tilt_speed_reward",
                            "level_reward",
                        ),
                        (shaping_sums / cfg["n_steps"]).cpu().tolist(),
                        strict=True,
                    )
                )
            write_json(args.output / "latest-rollout.json", record)
            print(json.dumps(record), flush=True)
            if args.max_rollouts and rollout >= args.max_rollouts:
                break
        save()
        obs_stats.export(normalizer)
        save_bundle(args.output, model, normalizer, manifest)
        while evaluation_process is not None or pending_evaluations:
            if evaluation_process is not None:
                evaluation_process.wait(timeout=cfg.get("evaluation_wait_s", 600))
            poll_evaluation()
        result = {
            "complete": True,
            "source_timesteps": original_steps,
            "num_timesteps": model.num_timesteps,
            "optimizer_steps": optimizer_steps(model),
            "rollouts": rollout,
            "checkpoint": str(args.output),
            "wall_s": time.time() - started,
            "target_reached": model.num_timesteps >= cfg["target_global_timesteps"],
            "limited_validation_run": bool(args.max_rollouts),
        }
        write_json(args.output / "result.json", result)
        progress.update(
            state="completed",
            updated_at=time.time(),
            timesteps=model.num_timesteps,
            last_checkpoint=last_checkpoint,
            completed_episodes=completed_episodes,
            training_successes=successes,
            training_episodes_by_start=episodes_by_start,
            training_successes_by_start=successes_by_start,
        )
        if completed_episodes != sum(episodes_by_start.values()):
            raise RuntimeError("Episode totals disagree with per-start counters")
    except Exception as error:
        progress.update(state="failed", error=repr(error), updated_at=time.time())
        raise
    finally:
        if evaluation_process is not None and evaluation_process.poll() is None:
            evaluation_process.terminate()
            evaluation_process.wait(timeout=30)
        write_json(args.output / "progress.json", progress)
        env.close()


if __name__ == "__main__":
    main()
