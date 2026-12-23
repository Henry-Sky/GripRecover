"""Compare two actor initializations on one known-reachable development goal."""

import argparse
import json
import statistics
from pathlib import Path

import yaml

from griprecover.evaluation.ppo import evaluate_ppo
from griprecover.policies.ppo import rl_metadata
from griprecover.robots.wuji import ROOT
from griprecover.training.ppo import train_ppo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/ppo_initialization")
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=ROOT / "configs/evaluation/ppo_initialization.yaml",
    )
    args = parser.parse_args()
    protocol = yaml.safe_load(args.protocol.read_text())
    if protocol["schema_version"] != 1:
        raise ValueError("Unsupported initialization study schema")
    base = yaml.safe_load((ROOT / protocol["training_config"]).read_text())
    evaluation = yaml.safe_load((ROOT / protocol["evaluation_config"]).read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "complete": False,
        "scope": "seen seed-0 goal; development learning diagnostic, no generalization",
        "metadata": rl_metadata(),
        "protocol": protocol,
        "training_config": base,
        "evaluation_config": evaluation,
        "runs": [],
    }
    try:
        for initialization in protocol["actor_initializations"]:
            for seed in protocol["training_seeds"]:
                cfg = {**base, "seed": seed, "actor_initialization": initialization}
                directory = args.output / initialization / f"seed_{seed}"
                training = train_ppo(cfg, directory)
                final = evaluate_ppo(
                    directory, evaluation, directory / "evaluation.json"
                )
                selected = min(
                    training["development_evaluations"],
                    key=lambda row: (
                        not row["is_success"],
                        -row["max_stable_duration_s"],
                        row["final_orientation_error_rad"],
                    ),
                )
                selected_result = (
                    final
                    if selected["timesteps"] == training["num_timesteps"]
                    else evaluate_ppo(
                        Path(selected["checkpoint"]),
                        evaluation,
                        directory / "selected_evaluation.json",
                    )
                )
                for result in (final, selected_result):
                    if any(
                        any(row.get("mujoco_warning_counts", []))
                        for row in result["episodes"]
                    ):
                        raise FloatingPointError(
                            "Numerical warnings in study evaluation"
                        )
                report["runs"].append(
                    {
                        "initialization": initialization,
                        "training_seed": seed,
                        "training": {
                            k: v
                            for k, v in training.items()
                            if k != "completed_episodes"
                        },
                        "completed_episodes": len(training["completed_episodes"]),
                        "training_episode_successes": sum(
                            row["is_success"] for row in training["completed_episodes"]
                        ),
                        "selected_development_checkpoint": selected,
                        "final_evaluation": final["episodes"],
                        "selected_evaluation": selected_result["episodes"],
                    }
                )
                (args.output / "summary.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
        report["summary"] = []
        for initialization in protocol["actor_initializations"]:
            rows = [x for x in report["runs"] if x["initialization"] == initialization]
            errors = [
                next(
                    e["final_orientation_error_rad"]
                    for e in row["final_evaluation"]
                    if e["controller"] == "ppo"
                )
                for row in rows
            ]
            report["summary"].append(
                {
                    "initialization": initialization,
                    "training_seeds": len(rows),
                    "final_successes": sum(
                        e["is_success"]
                        for row in rows
                        for e in row["final_evaluation"]
                        if e["controller"] == "ppo"
                    ),
                    "selected_development_successes": sum(
                        e["is_success"]
                        for row in rows
                        for e in row["selected_evaluation"]
                        if e["controller"] == "ppo"
                    ),
                    "final_error_mean_rad": statistics.mean(errors),
                    "final_error_population_std_rad": statistics.pstdev(errors),
                }
            )
        report["complete"] = True
    finally:
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
