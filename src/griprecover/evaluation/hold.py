"""Compare simple controllers while retaining reset failures in the denominator."""

import hashlib
import importlib.metadata
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from griprecover.envs.hold import HoldEnv, HoldResetError
from griprecover.robots.wuji import ROOT

DEFAULT_EVALUATION = ROOT / "configs/evaluation/hold_baselines.yaml"
CONTROLLERS = ("fixed", "open", "random")


def summarize(episodes: list[dict]) -> list[dict]:
    groups = {}
    for row in episodes:
        key = row["object"], row["variation"], row["controller"]
        groups.setdefault(key, []).append(row)
    result = []
    for (name, variation, controller), rows in groups.items():
        valid = [row for row in rows if row["reset_valid"]]
        successes = sum(row["is_success"] for row in rows)
        result.append(
            {
                "object": name,
                "variation": variation,
                "controller": controller,
                "attempted": len(rows),
                "initialized": len(valid),
                "initialization_failures": len(rows) - len(valid),
                "successes": successes,
                "success_rate_all_attempts": successes / len(rows),
                "success_rate_initialized": successes / len(valid) if valid else None,
                "outcomes": dict(Counter(row["outcome"] for row in rows)),
                "max_position_error_m": max(
                    (row["max_position_error_m"] for row in valid), default=None
                ),
                "mean_control_step_ms": float(
                    np.mean(
                        [
                            row["control_wall_time_s"] / row["steps"] * 1000
                            for row in valid
                        ]
                    )
                )
                if valid
                else None,
            }
        )
    return result


def run_metadata() -> dict:
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    dirty = bool(
        subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    )
    manifest = json.loads((ROOT / "assets/hands/wuji/source.json").read_text())
    return {
        "git_commit": git_commit,
        "git_dirty": dirty,
        "upstream_revision": manifest["revision"],
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("mujoco", "numpy", "gymnasium", "griprecover")
        },
    }


def _initialization_fingerprint(env: HoldEnv) -> str:
    values = np.concatenate(
        (
            env.data.qpos,
            env.data.qvel,
            env.data.ctrl,
            env.model.body_mass,
            env.model.body_inertia.ravel(),
            env.model.geom_friction.ravel(),
            env.target_pose,
        )
    )
    return hashlib.sha256(values.tobytes()).hexdigest()


def _episode(env, controller, seed, seed_offset, random_hold_steps, record_trace):
    rng = np.random.default_rng(seed_offset + seed)
    maximum_error = 0.0
    minimum_fingers = 5
    minimum_distance = 0.0
    action = env.reference_action.copy()
    steps = 0
    trace = []
    start = time.perf_counter()
    while True:
        if controller == "fixed":
            action = env.reference_action.copy()
        elif controller == "open":
            action = env.hand.targets_to_action(env.hand.home).astype(np.float32)
        elif steps % random_hold_steps == 0:
            action = rng.uniform(-1, 1, 20).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        maximum_error = max(maximum_error, info["position_error_m"])
        minimum_fingers = min(minimum_fingers, info["contact_fingers"])
        minimum_distance = min(
            minimum_distance, info["contacts"]["min_object_contact_distance_m"]
        )
        if record_trace:
            trace.append(
                {
                    "elapsed_s": info["elapsed_s"],
                    "object_position_palm_m": obs["state"][40:43].tolist(),
                    "contact_mask": obs["contact_mask"].tolist(),
                    "normal_force_n": obs["normal_force"].tolist(),
                    "requested_action": action.tolist(),
                    "executed_action": info["executed_action"].tolist(),
                    "reward": reward,
                }
            )
        if terminated or truncated:
            break
    outcome = (
        "success"
        if info["is_success"]
        else "time_limit"
        if truncated
        else info["failure_reason"]
    )
    return {
        "reset_valid": True,
        "outcome": outcome,
        "is_success": info["is_success"],
        "steps": steps,
        "duration_s": info["elapsed_s"],
        "control_wall_time_s": time.perf_counter() - start,
        "max_position_error_m": maximum_error,
        "final_orientation_error_rad": info["orientation_error_rad"],
        "min_contact_fingers": minimum_fingers,
        "min_object_contact_distance_m": minimum_distance,
        "mujoco_warning_counts": env.data.warning.number.tolist(),
    }, trace


def evaluate(config: dict, output: Path, *, progress=print) -> dict:
    if config["schema_version"] != 1:
        raise ValueError("Unsupported evaluation schema")
    if not config["controllers"] or any(
        c not in CONTROLLERS for c in config["controllers"]
    ):
        raise ValueError("Unknown or empty controller list")
    if config["seeds"]["count"] <= 0 or config["seeds"]["start"] < 0:
        raise ValueError("Expected a positive seed count and non-negative start")
    if config["random_action_hold_steps"] <= 0:
        raise ValueError("random_action_hold_steps must be positive")
    start_seed = config["seeds"]["start"]
    seeds = list(range(start_seed, start_seed + config["seeds"]["count"]))
    report = {
        "schema_version": 1,
        "complete": False,
        "scope": "engineering comparison; no learned policy or recovery claim",
        "metadata": run_metadata(),
        "evaluation_config": config,
        "resolved_task_configs": [],
        "episodes": [],
        "traces": [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        report["summary"] = summarize(report["episodes"])
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(output)

    for name in config["objects"]:
        for variation in config["variations"]:
            env = HoldEnv(object_name=name, variation=variation)
            report["resolved_task_configs"].append(
                {
                    "object": name,
                    "variation": variation,
                    "config": env.config,
                }
            )
            for seed in seeds:
                expected_fingerprint = None
                for controller_index, controller in enumerate(config["controllers"]):
                    identity = {
                        "object": name,
                        "variation": variation,
                        "seed": seed,
                        "controller": controller,
                    }
                    reset_start = time.perf_counter()
                    try:
                        _, info = env.reset(seed=seed)
                    except HoldResetError as error:
                        if controller_index:
                            raise AssertionError(
                                "A matched reset changed validity"
                            ) from error
                        for failed_controller in config["controllers"]:
                            report["episodes"].append(
                                {
                                    **identity,
                                    "controller": failed_controller,
                                    "reset_valid": False,
                                    "is_success": False,
                                    "outcome": "reset_failure",
                                    "reset_failure_reason": error.reason,
                                    "reset_parameters": error.details,
                                    "reset_wall_time_s": time.perf_counter()
                                    - reset_start,
                                }
                            )
                        break
                    reset_duration = time.perf_counter() - reset_start
                    fingerprint = _initialization_fingerprint(env)
                    if expected_fingerprint is None:
                        expected_fingerprint = fingerprint
                    elif fingerprint != expected_fingerprint:
                        raise AssertionError(
                            "Controllers received different initial states"
                        )
                    row, trace = _episode(
                        env,
                        controller,
                        seed,
                        config["controller_seed_offset"],
                        config["random_action_hold_steps"],
                        seed == seeds[0],
                    )
                    report["episodes"].append(
                        {
                            **identity,
                            **row,
                            "initial_state_fingerprint": fingerprint,
                            "reset_wall_time_s": reset_duration,
                            "reset_parameters": info["reset_parameters"],
                            "initial_object_penetration_m": info[
                                "initial_object_penetration_m"
                            ],
                        }
                    )
                    if trace:
                        report["traces"].append({**identity, "steps": trace})
            env.close()
            save()
            for row in report["summary"]:
                if row["object"] == name and row["variation"] == variation:
                    progress(
                        f"{name}/{variation}/{row['controller']}: initialized={row['initialized']}/{row['attempted']}, success={row['successes']}/{row['attempted']}, outcomes={row['outcomes']}",
                        flush=True,
                    )
    report["complete"] = True
    save()
    return report


def load_evaluation(path: Path = DEFAULT_EVALUATION) -> dict:
    return yaml.safe_load(path.read_text())
