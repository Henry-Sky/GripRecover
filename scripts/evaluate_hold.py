"""Run the pre-registered object/variation/controller Hold comparison."""

import argparse
from pathlib import Path

from griprecover.evaluation.hold import DEFAULT_EVALUATION, evaluate, load_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--episodes", type=int, help="Override per-group seed count for smoke tests"
    )
    args = parser.parse_args()
    config = load_evaluation(args.config)
    if args.episodes is not None:
        config["seeds"]["count"] = args.episodes
    output = args.output or Path(config["output"])
    report = evaluate(config, output)
    print(f"Complete: {len(report['episodes'])} matched trials; {output}")


if __name__ == "__main__":
    main()
