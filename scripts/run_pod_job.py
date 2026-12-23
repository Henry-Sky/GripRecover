"""One bounded training/evaluation attempt, invoked by the external guardian."""

import argparse
import json
from pathlib import Path

import yaml

from griprecover.evaluation.ppo import evaluate_ppo
from griprecover.training.ppo import train_ppo
from griprecover.training.runtime import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    previous = 0
    if args.resume:
        previous = json.loads((args.resume / "manifest.json").read_text())[
            "num_timesteps"
        ]
    remaining = cfg["total_timesteps"] - previous
    if remaining < 0:
        raise ValueError("Checkpoint exceeds target budget")
    if remaining:
        report = train_ppo(cfg, args.output, timesteps=remaining, resume=args.resume)
        checkpoint = args.output
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        checkpoint = args.resume
        report = {
            "complete": True,
            "num_timesteps": previous,
            "recovered_completed_checkpoint": True,
        }
    evaluation = evaluate_ppo(
        checkpoint,
        {
            "schema_version": 1,
            "controllers": ["fixed", "ppo"],
            "seeds": cfg["evaluation_seeds"],
            "deterministic": True,
        },
        args.output / "evaluation.json",
    )
    if any(any(row.get("mujoco_warning_counts", [])) for row in evaluation["episodes"]):
        raise FloatingPointError("Numerical evaluation warning")
    write_json(
        args.output / "result.json",
        {
            "complete": True,
            "training": report,
            "checkpoint": str(checkpoint),
            "evaluation": evaluation["summary"],
        },
    )


if __name__ == "__main__":
    main()
