"""Freeze matched pilot configs and evaluate the source on development seeds."""

import argparse
import concurrent.futures
import json
import subprocess
from pathlib import Path

import yaml

from griprecover.robots.wuji import ROOT
from griprecover.training.guardian import read_json, valid_checkpoint
from griprecover.training.runtime import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        default=ROOT / "configs/training/reorient90_precision_queue.yaml",
    )
    args = parser.parse_args()
    plan = yaml.safe_load(args.plan.read_text())
    directory = (ROOT / plan["output"]).parent
    directory.mkdir(parents=True, exist_ok=True)
    split = read_json(ROOT / plan["precision_selection"]["evaluation_split"])
    if not split:
        raise ValueError("Real precision bank and frozen split must be prepared first")
    directions = {
        str(x["seed"]): x["direction"] for x in split["development_direction_labels"]
    }
    configs = []
    for job in plan["pilots"]:
        cfg = yaml.safe_load((ROOT / job["config"]).read_text())
        assert valid_checkpoint(ROOT / cfg["source_checkpoint"])
        cfg.update(
            evaluation_seeds=split["development_seeds"],
            final_evaluation_seeds=split["development_seeds"],
            evaluation_directions=directions,
        )
        path = directory / f"config-{job['name']}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        job["config"] = str(path)
        configs.append(cfg)
    (directory / "queue-plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
    eval_config = directory / "development-evaluation.yaml"
    eval_config.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "controllers": ["fixed", "ppo"],
                "seeds": split["development_seeds"],
                "deterministic": True,
            }
        )
    )
    source = ROOT / configs[0]["source_checkpoint"]
    parent = source.parent
    sources = [source, parent / "step_77594624", parent / "step_76546048"]

    def evaluate(checkpoint):
        output = directory / (
            "baseline-evaluation.json"
            if checkpoint == source
            else f"source-evaluation-{checkpoint.name}.json"
        )
        if not read_json(output, {}).get("complete"):
            with output.with_suffix(".log").open("a") as stream:
                subprocess.run(
                    [
                        str(ROOT / ".venv/bin/python"),
                        "scripts/evaluate_ppo.py",
                        "--checkpoint",
                        str(checkpoint),
                        "--config",
                        str(eval_config),
                        "--output",
                        str(output),
                    ],
                    cwd=ROOT,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=1800,
                )
        return str(output)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(evaluate, sources))
    write_json(
        directory / "preparation.json",
        {
            "complete": True,
            "source_evaluations": results,
            "source_steps": 116883456,
            "pilot_additional_steps": 5046272,
            "pilot_target_steps": 121929728,
            "nominal_pilot_budget": 5000000,
            "scope": "Original full 90deg development evaluation only; held-out final seeds untouched",
        },
    )
    print(json.dumps({"complete": True, "output": str(directory)}))


if __name__ == "__main__":
    main()
