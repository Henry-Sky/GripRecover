"""Bounded per-arm GPU validation and actual continued-learning smoke runs."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml
from stable_baselines3 import PPO

from griprecover.robots.wuji import ROOT
from griprecover.training.runtime import write_json


def tensors_equal(left, right):
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            tensors_equal(left[k], right[k]) for k in left
        )
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(
            tensors_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=ROOT / "outputs/reorient90_precision_v1"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name in ("a_protected", "b_precision", "c_curriculum"):
        path = args.root / f"config-{name}.yaml"
        cfg = yaml.safe_load(path.read_text())
        report_path = ROOT / cfg["validation_report"]
        smoke = args.root / "smoke" / name
        old = json.loads(report_path.read_text()) if report_path.exists() else {}
        current = old.get("passed") and all(
            hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == digest
            for p, digest in old.get("source_files", {}).items()
        )
        if not current:
            suffix = f".previous-{time.time_ns()}"
            if report_path.parent.exists():
                report_path.parent.rename(report_path.parent.with_name(name + suffix))
            if smoke.exists():
                smoke.rename(smoke.with_name(name + suffix))
            subprocess.run(
                [
                    sys.executable,
                    "scripts/validate_warp.py",
                    "--config",
                    str(path),
                    "--output",
                    str(report_path.parent),
                ],
                cwd=ROOT,
                check=True,
                timeout=1800,
            )
        validation = json.loads(report_path.read_text())
        if not validation.get("passed"):
            raise RuntimeError(f"GPU validation failed: {name}")
        if not (smoke / "result.json").exists():
            subprocess.run(
                [
                    sys.executable,
                    "scripts/train_gpu_reorient.py",
                    "--config",
                    str(path),
                    "--output",
                    str(smoke),
                    "--max-rollouts",
                    "4",
                ],
                cwd=ROOT,
                check=True,
                timeout=1800,
            )
        result = json.loads((smoke / "result.json").read_text())
        source = PPO.load(ROOT / cfg["source_checkpoint"] / "model.zip", device="cpu")
        initial = PPO.load(smoke / "checkpoints/step_116883456/model.zip", device="cpu")
        final = PPO.load(smoke / "model.zip", device="cpu")
        same_weights = tensors_equal(
            source.policy.state_dict(), initial.policy.state_dict()
        )
        same_adam = tensors_equal(
            source.policy.optimizer.state_dict(), initial.policy.optimizer.state_dict()
        )
        changed = sum(
            not torch.equal(v, final.policy.state_dict()[k])
            for k, v in source.policy.state_dict().items()
        )
        source_manifest = json.loads(
            (ROOT / cfg["source_checkpoint"] / "manifest.json").read_text()
        )
        final_manifest = json.loads((smoke / "manifest.json").read_text())
        progress = json.loads((smoke / "progress.json").read_text())
        record_count = sum(1 for _ in (smoke / "episodes.jsonl").open())
        passed = (
            result["complete"]
            and result["rollouts"] == 4
            and result["num_timesteps"] == 117145600
            and same_weights
            and same_adam
            and changed > 0
            and record_count == progress["completed_episodes"]
            and sum(progress["training_episodes_by_start"].values()) == record_count
            and final_manifest["optimizer_steps"] > source_manifest["optimizer_steps"]
            and final_manifest["normalization"]["observation_count"]
            > source_manifest["normalization"]["observation_count"]
        )
        validation["training_smoke"] = {
            "passed": passed,
            "output": str(smoke),
            "result": result,
            "source_weights_exact": same_weights,
            "source_adam_exact": same_adam,
            "changed_parameter_tensors": changed,
            "completed_episodes": record_count,
            "per_start_episodes": progress["training_episodes_by_start"],
            "per_start_successes": progress["training_successes_by_start"],
            "optimizer_before": source_manifest["optimizer_steps"],
            "optimizer_after": final_manifest["optimizer_steps"],
        }
        validation.setdefault("mac_replay", {"passed": False})
        write_json(report_path, validation)
        if not passed:
            raise RuntimeError(f"Actual PPO continuation smoke failed: {name}")
        print(
            json.dumps(
                {
                    "arm": name,
                    "gpu_validation": True,
                    "training_smoke": True,
                    "episodes": record_count,
                }
            ),
            flush=True,
        )
        del source, initial, final


if __name__ == "__main__":
    main()
