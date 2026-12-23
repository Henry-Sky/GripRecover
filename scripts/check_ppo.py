"""Exercise three short CPU jobs, checkpoint continuation and matched evaluation."""

import argparse
import json
import statistics
from pathlib import Path

import yaml

from griprecover.evaluation.ppo import evaluate_ppo
from griprecover.policies.ppo import rl_metadata
from griprecover.robots.wuji import ROOT
from griprecover.training.ppo import train_ppo


def compact_training(report: dict) -> dict:
    return {
        **{k: v for k, v in report.items() if k not in ("completed_episodes",)},
        "completed_episode_count": len(report["completed_episodes"]),
        "completed_episode_successes": sum(
            row["is_success"] for row in report["completed_episodes"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/ppo_smoke"))
    args = parser.parse_args()
    training = yaml.safe_load((ROOT / "configs/training/ppo_smoke.yaml").read_text())
    evaluation = yaml.safe_load(
        (ROOT / "configs/evaluation/ppo_smoke.yaml").read_text()
    )
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "complete": False,
        "scope": "three-seed CPU integration check; not a convergence experiment",
        "metadata": rl_metadata(),
        "training_config": training,
        "evaluation_config": evaluation,
        "runs": [],
    }
    try:
        for seed in evaluation["training_seeds"]:
            config = {**training, "seed": seed}
            initial = args.output / f"seed_{seed}/initial"
            continued = args.output / f"seed_{seed}/continued"
            first = train_ppo(config, initial)
            second = train_ppo(
                config,
                continued,
                timesteps=evaluation["continuation_timesteps"],
                resume=initial,
            )
            result = evaluate_ppo(
                continued, evaluation, args.output / f"seed_{seed}/evaluation.json"
            )
            if any(
                any(row.get("mujoco_warning_counts", [])) for row in result["episodes"]
            ):
                raise FloatingPointError("MuJoCo warnings during evaluation")
            report["runs"].append(
                {
                    "training_seed": seed,
                    "initial_training": compact_training(first),
                    "continued_training": compact_training(second),
                    "evaluation": {
                        key: result[key]
                        for key in ("metadata", "complete", "episodes", "summary")
                    },
                }
            )
            (args.output / "summary.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
        rates = [
            next(
                row["successes"] / row["attempted"]
                for row in run["evaluation"]["summary"]
                if row["controller"] == "ppo"
            )
            for run in report["runs"]
        ]
        report.update(
            complete=True,
            ppo_success_rate_mean=statistics.mean(rates),
            ppo_success_rate_population_std=statistics.pstdev(rates),
        )
    finally:
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Three-seed PPO check complete: {args.output / 'summary.json'}")


if __name__ == "__main__":
    main()
