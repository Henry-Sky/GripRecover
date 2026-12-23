"""Reproducible small-budget Mac baselines and Pod learned-model comparison."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import yaml

from griprecover.envs.hold import HoldResetError
from griprecover.envs.tasks import make_task
from griprecover.evaluation.ppo import evaluate_ppo
from griprecover.policies.ppo import FrozenPPOPolicy, rl_metadata
from griprecover.robots.wuji import ROOT
from griprecover.training.ppo import train_ppo
from griprecover.worldmodels.mlp import train_world_model


def training_config(task, protocol, world_model=None):
    cfg = yaml.safe_load((ROOT / "configs/training/ppo_smoke.yaml").read_text())
    cfg.update(
        task=task,
        task_config=f"configs/tasks/{task}.yaml",
        seed=protocol["training_seed"],
        total_timesteps=protocol["ppo_timesteps"],
        actor_initialization="grasp",
        scope="phase-one engineering comparison; not a convergence claim",
    )
    cfg["ppo"].update(n_steps=protocol["ppo_rollout_steps"])
    cfg["ppo"]["policy_kwargs"]["log_std_init"] = float(np.log(0.12))
    if world_model is not None:
        cfg["world_model"] = str(world_model)
    return cfg


def collect_dataset(protocol, artifacts):
    rows, episodes = [], []
    for task in protocol["tasks"]:
        cfg = training_config(task, protocol)
        env = make_task(cfg)
        policy = FrozenPPOPolicy(artifacts / task / "ppo", env)
        for is_train, seeds in (
            (True, protocol["dataset_train_seeds"]),
            (False, protocol["dataset_validation_seeds"]),
        ):
            for seed, controller in zip(
                seeds, protocol["dataset_controllers"], strict=True
            ):
                episode_id = len(episodes)
                record = {
                    "episode_id": episode_id,
                    "task": task,
                    "seed": seed,
                    "controller": controller,
                    "is_train": is_train,
                }
                try:
                    obs, _ = env.reset(seed=seed)
                except HoldResetError as error:
                    episodes.append(
                        {**record, "reset_valid": False, "reason": error.reason}
                    )
                    continue
                rng = np.random.default_rng(seed + 50000)
                step = 0
                while True:
                    if controller == "fixed":
                        action = env.reference_action.copy()
                    elif controller == "ppo":
                        action = policy.action(obs)
                    elif step % 10 == 0:
                        # Modest exploration about a known grasp; actual bounded commands recorded.
                        action = np.clip(
                            env.reference_action + rng.normal(0, 0.2, 20), -1, 1
                        )
                    following, reward, terminated, truncated, info = env.step(action)
                    if info["numerical_warning"]:
                        raise FloatingPointError(
                            "Numerical warning in dataset collection"
                        )
                    rows.append(
                        {
                            "state": obs["state"],
                            "action": info["executed_action"],
                            "requested_action": np.asarray(action, dtype=np.float32),
                            "next_state": following["state"],
                            "contact_mask": obs["contact_mask"],
                            "next_contact_mask": following["contact_mask"],
                            "normal_force": obs["normal_force"],
                            "next_normal_force": following["normal_force"],
                            "reward": reward,
                            "terminated": terminated,
                            "truncated": truncated,
                            "episode_id": episode_id,
                            "is_train": is_train,
                        }
                    )
                    obs = following
                    step += 1
                    if terminated or truncated:
                        break
                episodes.append(
                    {
                        **record,
                        "reset_valid": True,
                        "steps": step,
                        "is_success": info["is_success"],
                    }
                )
        env.close()
    if not rows:
        raise ValueError("Empty dataset")
    np.savez_compressed(
        artifacts / "transitions.npz",
        **{key: np.asarray([row[key] for row in rows]) for key in rows[0]},
    )
    report = {
        "metadata": rl_metadata(),
        "transitions": len(rows),
        "episodes": episodes,
        "state_definition": "53-dimensional simulator state in palm frame; actual executed action",
    }
    (artifacts / "dataset.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("mac", "pod"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mac-artifacts", type=Path)
    parser.add_argument(
        "--protocol", type=Path, default=ROOT / "configs/evaluation/phase_one.yaml"
    )
    args = parser.parse_args()
    protocol = yaml.safe_load(args.protocol.read_text())
    if protocol["schema_version"] != 1:
        raise ValueError("Unsupported phase-one protocol")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "complete": False,
        "stage": args.stage,
        "metadata": rl_metadata(),
        "protocol": protocol,
        "runs": [],
    }
    evaluation = {
        "schema_version": 1,
        "controllers": ["fixed", "ppo"],
        "seeds": protocol["evaluation_seeds"],
        "deterministic": True,
    }
    try:
        methods = ["ppo"] if args.stage == "mac" else ["ppo", "wm_ppo"]
        wm = None
        if args.stage == "pod":
            if args.mac_artifacts is None:
                parser.error("--mac-artifacts is required for pod")
            report["mac_metadata"] = json.loads(
                (args.mac_artifacts / "summary.json").read_text()
            )["metadata"]
            if report["mac_metadata"]["git_commit"] != report["metadata"]["git_commit"]:
                raise ValueError("Mac and Pod source commits differ")
            wm = args.output.resolve() / "worldmodel"
            report["world_model_training"] = train_world_model(
                args.mac_artifacts / "transitions.npz",
                wm,
                epochs=protocol["world_model_epochs"],
                seed=protocol["training_seed"],
            )
        for task in protocol["tasks"]:
            for method in methods:
                cfg = training_config(
                    task, protocol, wm if method == "wm_ppo" else None
                )
                directory = args.output / task / method
                training = train_ppo(copy.deepcopy(cfg), directory)
                result = evaluate_ppo(
                    directory, evaluation, directory / "evaluation.json"
                )
                if any(
                    any(row.get("mujoco_warning_counts", []))
                    for row in result["episodes"]
                ):
                    raise FloatingPointError("Evaluation warning")
                report["runs"].append(
                    {
                        "task": task,
                        "method": method,
                        "training": {
                            k: v
                            for k, v in training.items()
                            if k != "completed_episodes"
                        },
                        "training_completed_episodes": len(
                            training["completed_episodes"]
                        ),
                        "evaluation": {
                            k: result[k] for k in ("metadata", "episodes", "summary")
                        },
                    }
                )
                (args.output / "summary.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
        if args.stage == "mac":
            report["dataset"] = collect_dataset(protocol, args.output)
        report["complete"] = True
    finally:
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Phase-one {args.stage} complete: {args.output / 'summary.json'}", flush=True
    )


if __name__ == "__main__":
    main()
