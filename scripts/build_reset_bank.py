"""Record explicitly finite, validated CPU initial states for GPU reset parity."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from griprecover.envs.tasks import make_task
from griprecover.evaluation.hold import run_metadata

_env = None


def initialize(config):
    global _env
    _env = make_task(config)


def prepare(seed):
    observation, _ = _env.reset(seed=seed)
    return {
        "seed": seed,
        "qpos": _env.data.qpos.copy(),
        "qvel": _env.data.qvel.copy(),
        "qacc_warmstart": _env.data.qacc_warmstart.copy(),
        "ctrl": _env.data.ctrl.copy(),
        "state": observation["state"],
        "target": observation["target_pose"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=2048)
    p.add_argument("--first-seed", type=int, default=40000)
    p.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    metadata = run_metadata()
    try:
        with ProcessPoolExecutor(
            max_workers=min(a.workers, os.cpu_count()),
            initializer=initialize,
            initargs=(cfg,),
        ) as pool:
            rows = list(
                pool.map(
                    prepare, range(a.first_seed, a.first_seed + a.count), chunksize=8
                )
            )
        np.savez(
            a.output / "bank.npz",
            **{k: np.asarray([r[k] for r in rows]) for k in rows[0]},
        )
        report = {
            "complete": True,
            "scope": "finite CPU reset bank; changes reset sampling from continuous draws to bank draws",
            "config": cfg,
            "count": a.count,
            "first_seed": a.first_seed,
            "metadata": metadata,
            "sha256": hashlib.sha256((a.output / "bank.npz").read_bytes()).hexdigest(),
        }
    except Exception as error:
        report = {"complete": False, "error": repr(error), "metadata": metadata}
        raise
    finally:
        (a.output / "manifest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
