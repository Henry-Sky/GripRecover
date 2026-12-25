"""Compare frozen deterministic PPO with fixed grasp on matched initializations."""

import json
import math
from pathlib import Path

import numpy as np

from griprecover.envs.hold import HoldResetError
from griprecover.envs.tasks import make_task
from griprecover.evaluation.hold import _initialization_fingerprint
from griprecover.policies.ppo import FrozenPPOPolicy, rl_metadata


def evaluate_ppo(directory: Path, config: dict, output: Path) -> dict:
    if (
        config["schema_version"] != 1
        or config["controllers"] != ["fixed", "ppo"]
        or config["deterministic"] is not True
        or not config["seeds"]
        or len(set(config["seeds"])) != len(config["seeds"])
        or min(config["seeds"]) < 0
    ):
        raise ValueError("Invalid paired PPO evaluation configuration")
    saved = json.loads((directory / "manifest.json").read_text())
    cfg = saved["training_config"]
    env = make_task(cfg)
    report = {
        "schema_version": 1,
        "complete": False,
        "scope": "engineering evaluation after short training, not convergence evidence",
        "metadata": rl_metadata(),
        "bundle": str(directory),
        "bundle_manifest": saved,
        "evaluation_config": config,
        "episodes": [],
        "traces": [],
    }
    try:
        policy = FrozenPPOPolicy(directory, env)
        for seed in config["seeds"]:
            fingerprint = None
            for controller in config["controllers"]:
                try:
                    observation, reset_info = env.reset(seed=seed)
                except HoldResetError as error:
                    if fingerprint is not None:
                        raise AssertionError(
                            "A matched reset changed validity"
                        ) from error
                    report["episodes"].extend(
                        {
                            "seed": seed,
                            "controller": name,
                            "reset_valid": False,
                            "is_success": False,
                            "outcome": "reset_failure",
                            "reason": error.reason,
                            "details": error.details,
                        }
                        for name in config["controllers"]
                    )
                    break
                current = _initialization_fingerprint(env)
                if fingerprint is not None and current != fingerprint:
                    raise AssertionError(
                        "Controllers received different initial states"
                    )
                fingerprint = current
                trace = []
                shaping_sums = [0.0, 0.0, 0.0]
                shaping_steps = 0
                total_reward = 0.0
                distances, errors, contacts = [], [], []
                max_stable = 0.0
                reward_totals = {}
                while True:
                    action = (
                        env.reference_action
                        if controller == "fixed"
                        else policy.action(observation)
                    )
                    observation, reward, terminated, truncated, info = env.step(action)
                    total_reward += reward
                    distances.append(info["position_error_m"])
                    errors.append(info["orientation_error_rad"])
                    contacts.append(info["contact_fingers"])
                    max_stable = max(max_stable, info["stable_duration_s"])
                    for name, value in info.get("reward_terms", {}).items():
                        if name != "far_weight":
                            reward_totals[name] = reward_totals.get(name, 0.0) + float(
                                value
                            )
                    if "shaping_metrics" in info:
                        metrics = info["shaping_metrics"]
                        for i, value in enumerate(
                            (
                                metrics["interfinger_normal_force_n"],
                                math.degrees(metrics["tilt_rad"]),
                                math.sqrt(metrics["tilt_speed_sq"]),
                            )
                        ):
                            shaping_sums[i] += value
                        shaping_steps += 1
                    if seed == config["seeds"][0]:
                        trace.append(
                            {
                                "elapsed_s": info["elapsed_s"],
                                "observation": {
                                    k: v.tolist() for k, v in observation.items()
                                },
                                "requested_action": action.tolist(),
                                "executed_action": info["executed_action"].tolist(),
                                "reward": reward,
                                "stable_duration_s": info["stable_duration_s"],
                            }
                        )
                    if terminated or truncated:
                        break
                report["episodes"].append(
                    {
                        "seed": seed,
                        "controller": controller,
                        "reset_valid": True,
                        "initial_state_fingerprint": current,
                        "target_angle_rad": reset_info.get("target_angle_rad"),
                        "is_success": info["is_success"],
                        "outcome": "success"
                        if info["is_success"]
                        else "time_limit"
                        if truncated
                        else info["failure_reason"],
                        "terminated": terminated,
                        "truncated": truncated,
                        "duration_s": info["elapsed_s"],
                        "episode_reward": total_reward,
                        "final_orientation_error_rad": info["orientation_error_rad"],
                        "net_rotation_rad": info.get("net_rotation_rad"),
                        "stable_duration_s": info["stable_duration_s"],
                        "contact_fingers": info["contact_fingers"],
                        "mujoco_warning_counts": env.data.warning.number.tolist(),
                        "task_metrics": {
                            "mean_displacement_m": float(np.mean(distances)),
                            "p95_displacement_m": float(np.quantile(distances, 0.95)),
                            "max_displacement_m": max(distances),
                            "fraction_beyond_20mm": float(
                                np.mean(np.array(distances) > 0.02)
                            ),
                            "mean_contact_fingers": float(np.mean(contacts)),
                            "fraction_under_2_contacts": float(
                                np.mean(np.array(contacts) < 2)
                            ),
                            "minimum_error_deg": math.degrees(min(errors)),
                            "steps_within_3deg": int(
                                np.count_nonzero(np.array(errors) <= np.deg2rad(3))
                            ),
                            "steps_within_5deg": int(
                                np.count_nonzero(np.array(errors) <= np.deg2rad(5))
                            ),
                            "max_stable_duration_s": max_stable,
                            "reward_term_sums": reward_totals,
                        },
                    }
                )
                if trace:
                    report["traces"].append(
                        {"seed": seed, "controller": controller, "steps": trace}
                    )
                if shaping_steps:
                    report["episodes"][-1]["shaping_means"] = dict(
                        zip(
                            (
                                "interfinger_normal_force_n",
                                "tilt_deg",
                                "tilt_speed_rad_s",
                            ),
                            [x / shaping_steps for x in shaping_sums],
                            strict=True,
                        )
                    )
                print(
                    f"seed={seed} {controller}: {report['episodes'][-1]['outcome']}",
                    flush=True,
                )
        report["summary"] = [
            {
                "controller": name,
                "attempted": len(config["seeds"]),
                "initialized": sum(
                    row["reset_valid"]
                    for row in report["episodes"]
                    if row["controller"] == name
                ),
                "successes": sum(
                    row["is_success"]
                    for row in report["episodes"]
                    if row["controller"] == name
                ),
            }
            for name in config["controllers"]
        ]
        report["complete"] = True
        return report
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        env.close()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
