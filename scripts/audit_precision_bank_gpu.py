"""Audit every real snapshot on GPU; never discard canonical reset attempts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from griprecover.backends.warp_reorient import WarpReorientBatch
from griprecover.training.runtime import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    torch.set_num_threads(4)
    torch.cuda.set_device(cfg["device"])
    source = Path(cfg["reset_bank"])
    manifest = json.loads((source / "manifest.json").read_text())
    with np.load(source / "bank.npz") as loaded:
        arrays = {k: loaded[k].copy() for k in loaded.files}
    args.output.mkdir(parents=True, exist_ok=False)
    gpu = WarpReorientBatch(
        cfg,
        source,
        cfg["num_envs"],
        device=cfg["device"],
        contacts=cfg["contacts_per_world"],
        constraints=cfg["constraints_per_world"],
    )
    records = []
    try:
        for start in range(0, len(arrays["kind"]), cfg["num_envs"]):
            ids = np.arange(start, min(start + cfg["num_envs"], len(arrays["kind"])))
            padded = np.pad(ids, (0, cfg["num_envs"] - len(ids)), mode="edge")
            try:
                gpu.reset(
                    torch.ones(cfg["num_envs"], device=cfg["device"], dtype=torch.bool),
                    bank_ids=padded,
                )
            except RuntimeError as error:
                if (
                    str(error)
                    != "Transferred reset invalid on GPU; no hidden resampling"
                ):
                    raise
            _, info = gpu.observe()
            for j, index in enumerate(ids):
                reasons = []
                if bool(info["failed"][j]):
                    reasons.append("failed")
                if int(info["contact_fingers"][j]) < 2:
                    reasons.append("contact_fingers")
                if (
                    int(arrays["kind"][index])
                    and float(info["position_error"][j]) > 0.02
                ):
                    reasons.append("position")
                records.append(
                    {
                        "index": int(index),
                        "kind": int(arrays["kind"][index]),
                        "valid": not reasons,
                        "reasons": reasons,
                        "contact_fingers": int(info["contact_fingers"][j]),
                        "position_error_m": float(info["position_error"][j]),
                        "error_deg": float(torch.rad2deg(info["error"][j])),
                    }
                )
    finally:
        gpu.close()
    write_json(args.output / "gpu-attempts.json", records)
    if any(not r["valid"] and r["kind"] == 0 for r in records):
        raise RuntimeError(
            "Canonical resets failed: not discarded or silently resampled"
        )
    kept = np.asarray([r["index"] for r in records if r["valid"]])
    provenance = json.loads((source / "sample-provenance.json").read_text())
    nfull = manifest["full_count"]
    selected = [provenance[i - nfull] for i in kept if i >= nfull]
    buckets = {
        b: sum(x["bucket"] == b for x in selected) for b in manifest["bucket_counts"]
    }
    if any(n < 32 for n in buckets.values()):
        raise RuntimeError(f"Too few genuinely GPU-valid precision states: {buckets}")
    np.savez(args.output / "bank.npz", **{k: v[kept] for k, v in arrays.items()})
    directions = {
        b: {
            str(s): sum(
                x["bucket"] == b and x["target_direction"] == s for x in selected
            )
            for s in (-1, 1)
        }
        for b in buckets
    }
    manifest.update(
        count=len(kept),
        bucket_counts=buckets,
        bucket_directions=directions,
        source_bank=str(source),
        gpu_candidate_attempts=len(records),
        gpu_rejected_auxiliary=sum(not r["valid"] for r in records),
        sha256=hashlib.sha256((args.output / "bank.npz").read_bytes()).hexdigest(),
    )
    write_json(args.output / "sample-provenance.json", selected)
    write_json(
        args.output / "evaluation-split.json",
        json.loads((source / "evaluation-split.json").read_text()),
    )
    write_json(args.output / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "complete": True,
                "full_count_unchanged": nfull,
                "gpu_candidates": len(records),
                "rejected_auxiliary": manifest["gpu_rejected_auxiliary"],
                "buckets": buckets,
            }
        )
    )


if __name__ == "__main__":
    main()
