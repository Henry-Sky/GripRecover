"""Train a short CPU PPO job or continue from a project checkpoint bundle."""

import argparse
import json
from pathlib import Path

import yaml

from griprecover.robots.wuji import ROOT
from griprecover.training.ppo import train_ppo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/training/ppo_smoke.yaml"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.seed is not None:
        cfg["seed"] = args.seed
    report = train_ppo(cfg, args.output, timesteps=args.timesteps, resume=args.resume)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
