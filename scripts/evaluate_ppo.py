"""Evaluate a saved PPO bundle and fixed control on the same frozen seeds."""

import argparse
import json
from pathlib import Path

import yaml

from griprecover.evaluation.ppo import evaluate_ppo
from griprecover.robots.wuji import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/evaluation/ppo_smoke.yaml"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/ppo_evaluation.json")
    )
    args = parser.parse_args()
    report = evaluate_ppo(
        args.checkpoint, yaml.safe_load(args.config.read_text()), args.output
    )
    print(json.dumps(report["summary"], indent=2))
    if any(any(row.get("mujoco_warning_counts", [])) for row in report["episodes"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
