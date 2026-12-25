"""Collect bounded real-policy snapshots; freeze evaluation seeds before learning."""

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from griprecover.envs.tasks import make_task
from griprecover.policies.ppo import FrozenPPOPolicy
from griprecover.training.runtime import write_json

ENV = POLICIES = None
FIELDS = ("qpos", "qvel", "qacc_warmstart", "ctrl", "state", "target")
BUCKETS = ("hold_0_3", "adjust_3_6", "correct_6_10", "stalled_10_20")


def initialize(config, checkpoints):
    global ENV, POLICIES
    ENV = make_task(config)
    POLICIES = [FrozenPPOPolicy(Path(p), ENV) for p in checkpoints]
    torch.set_num_threads(1)


def collect(item):
    donor, seed = item
    env, policy = ENV, POLICIES[donor]
    audit = {"donor": donor, "seed": seed, "reset_valid": False, "counts": {}}
    try:
        obs, info = env.reset(seed=seed)
    except Exception as error:
        audit["error"] = repr(error)
        return audit, []
    audit.update(reset_valid=True, target_angle_rad=info["target_angle_rad"])
    goal = env.target_pose.copy()
    samples = []
    counts = dict.fromkeys(BUCKETS, 0)
    for step in range(400):
        obs, _, term, trunc, info = env.step(policy.action(obs))
        error = float(np.rad2deg(info["orientation_error_rad"]))
        if step % 5 == 0 and not info["failed"]:
            bucket = next(
                (
                    name
                    for name, upper in zip(BUCKETS, (3, 6, 10, 20), strict=True)
                    if error <= upper
                ),
                None,
            )
            valid = (
                bucket is not None
                and info["contact_fingers"] >= 2
                and info["position_error_m"] <= 0.02
                and info["linear_speed_m_s"] <= 0.02
                and info["stability_angular_speed_rad_s"] <= 0.3
                and info["contacts"]["min_object_contact_distance_m"] >= -0.001
                and not env.data.warning.number.any()
                and np.isfinite(env.data.qpos).all()
                and np.isfinite(env.data.qvel).all()
                and np.max(
                    abs(
                        env.data.ctrl[env.hand.actuator_ids]
                        - env.data.qpos[env.hand.qpos_indices]
                    )
                )
                <= 0.350001
            )
            if valid and counts[bucket] < 12:
                assert np.array_equal(env.target_pose, goal)
                row = {
                    k: getattr(env.data, k).copy()
                    for k in ("qpos", "qvel", "qacc_warmstart", "ctrl")
                }
                row.update(
                    state=obs["state"].copy(),
                    target=goal.copy(),
                    seed=seed,
                    kind=2 if bucket == "stalled_10_20" else 1,
                    bucket=bucket,
                    error_deg=error,
                    donor=donor,
                    elapsed_s=(step + 1) * 0.02,
                    target_direction=1 if audit["target_angle_rad"] > 0 else -1,
                )
                samples.append(row)
                counts[bucket] += 1
        if term or trunc:
            audit.update(
                is_success=info["is_success"],
                final_error_deg=error,
                steps=step + 1,
                outcome="terminated" if term else "timeout",
            )
            break
    audit["counts"] = counts
    return audit, samples


def balanced_seeds(env, start, per_direction):
    groups = {-1: [], 1: []}
    attempts = []
    for seed in range(start, start + 512):
        _, info = env.reset(seed=seed)
        sign = 1 if info["target_angle_rad"] > 0 else -1
        attempts.append({"seed": seed, "direction": sign})
        if len(groups[sign]) < per_direction:
            groups[sign].append(seed)
        if all(len(x) == per_direction for x in groups.values()):
            return sorted(groups[-1] + groups[1]), attempts
    raise RuntimeError("Could not freeze balanced target labels in bounded seed range")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument(
        "--source-run",
        type=Path,
        default=Path("outputs/reorient90_angle_priority_large_v1"),
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    previous = args.source_run / "reorient_gpu_ppo/attempt_1"
    checkpoints = [
        previous / "checkpoints" / f"step_{s}" for s in (77594624, 76546048, 116883456)
    ]
    saved = json.loads((checkpoints[-1] / "manifest.json").read_text())
    cfg = saved["training_config"]["gpu_config"]
    env = make_task(cfg)
    dev, labels = balanced_seeds(env, 31000, 16)
    final, final_labels = balanced_seeds(env, 33000, 32)
    env.close()
    write_json(
        args.output / "evaluation-split.json",
        {
            "development_seeds": dev,
            "final_seeds": final,
            "development_direction_labels": labels,
            "final_direction_labels": final_labels,
            "scope": "Frozen from reset target labels only; no policy outcomes examined",
        },
    )
    seeds = set(range(40000, 40032))
    with (previous / "episodes.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["is_success"]:
                seeds.add(row["seed"])
    assert not seeds.intersection(dev + final)
    jobs = [(i, seed) for i in range(len(checkpoints)) for seed in sorted(seeds)]
    audits, samples = [], []
    counts = dict.fromkeys(BUCKETS, 0)
    pools = {(bucket, sign): [] for bucket in BUCKETS for sign in (-1, 1)}
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(cfg, [str(p) for p in checkpoints]),
    ) as pool:
        for audit, found in pool.map(collect, jobs, chunksize=1):
            audits.append(audit)
            for row in found:
                bucket = row["bucket"]
                pool = pools[bucket, row["target_direction"]]
                if len(pool) < 512:
                    pool.append(row)
                    counts[bucket] += 1
            write_json(
                args.output / "progress.json",
                {
                    "state": "collecting",
                    "episodes_done": len(audits),
                    "episodes_target": len(jobs),
                    "counts": counts,
                },
            )
    for bucket in BUCKETS:
        negative, positive = pools[bucket, -1], pools[bucket, 1]
        selected = negative[:256] + positive[:256]
        selected += (negative[256:] + positive[256:])[: 512 - len(selected)]
        samples.extend(selected)
        counts[bucket] = len(selected)
    write_json(args.output / "attempts.json", audits)
    write_json(
        args.output / "sample-provenance.json",
        [
            {
                k: row[k]
                for k in (
                    "seed",
                    "donor",
                    "elapsed_s",
                    "error_deg",
                    "bucket",
                    "target_direction",
                )
            }
            for row in samples
        ],
    )
    if any(count < 32 for count in counts.values()):
        raise RuntimeError(
            f"Insufficient genuine precision states; no resampling: {counts}"
        )
    source = Path(cfg["reset_bank"])
    with np.load(source / "bank.npz") as loaded:
        full = loaded["kind"] == 0
        arrays = {
            k: np.concatenate((loaded[k][full], np.asarray([r[k] for r in samples])))
            for k in (*FIELDS, "seed")
        }
        nfull = int(full.sum())
        q, target = loaded["state"][full, 43:47], loaded["target"][full, 3:]
        relative_w = np.sum(target * q, axis=1)
        relative_x = (
            -target[:, 0] * q[:, 1]
            + target[:, 1] * q[:, 0]
            - target[:, 2] * q[:, 3]
            + target[:, 3] * q[:, 2]
        )
        arrays["direction"] = np.concatenate(
            (
                np.where(relative_w * relative_x > 0, 1, -1),
                np.asarray([r["target_direction"] for r in samples]),
            )
        )
    arrays["kind"] = np.concatenate(
        (np.zeros(nfull, dtype=np.int64), np.asarray([r["kind"] for r in samples]))
    )
    np.savez(args.output / "bank.npz", **arrays)
    directions = {
        b: {
            str(sign): sum(
                r["bucket"] == b and r["target_direction"] == sign for r in samples
            )
            for sign in (-1, 1)
        }
        for b in BUCKETS
    }
    write_json(
        args.output / "manifest.json",
        {
            "complete": True,
            "config": cfg,
            "count": len(arrays["kind"]),
            "full_count": nfull,
            "bucket_counts": counts,
            "bucket_directions": directions,
            "collection_episodes_attempted": len(audits),
            "collection_reset_failures": sum(not r["reset_valid"] for r in audits),
            "donor_checkpoints": [str(p) for p in checkpoints],
            "sha256": hashlib.sha256(
                (args.output / "bank.npz").read_bytes()
            ).hexdigest(),
            "scope": "Actual CPU-policy rollout snapshots, fixed original 90deg goals; auxiliary successes never count as full-start successes",
        },
    )
    write_json(args.output / "progress.json", {"state": "completed", "counts": counts})
    print(json.dumps({"complete": True, "counts": counts, "directions": directions}))


if __name__ == "__main__":
    main()
