"""Build a finite, audited synthetic near/full start mixture for a fixed 90deg goal."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from griprecover.envs.tasks import make_task
from griprecover.evaluation.hold import run_metadata
from griprecover.training.reset_bank import cube_symmetry_near_start, restore_bank_row

_env = _base = _spec = None


def initialize(config, path):
    global _env, _base, _spec
    _spec = config["curriculum"]
    _env = make_task(config)
    _env.reset(seed=40000)
    with np.load(path) as arrays:
        _base = {k: arrays[k].copy() for k in arrays.files}


def prepare(index):
    env = _env
    restore_bank_row(env, _base, index)
    frozen_goal = env.target_pose.copy()
    cube_symmetry_near_start(env)
    # Settle for one second without moving the goal or applying object forces.
    for _ in range(round(_spec["settle_s"] / env.hand.control_timestep)):
        env.hand.step(env.hand.targets_to_action(env.data.ctrl[env.hand.actuator_ids]))
    observation, info = env._observe()
    assert np.array_equal(env.target_pose, frozen_goal)
    hold = env.config["hold"]
    reasons = []
    if info["failed"] or env.data.warning.number.any():
        reasons.append("failure_or_warning")
    if info["contact_fingers"] < hold["required_contact_fingers"]:
        reasons.append("contact")
    if info["linear_speed_m_s"] > hold["linear_speed_tolerance_m_s"]:
        reasons.append("linear_speed")
    if info["stability_angular_speed_rad_s"] > hold["angular_speed_tolerance_rad_s"]:
        reasons.append("angular_speed")
    if info["position_error_m"] > hold["position_tolerance_m"]:
        reasons.append("position")
    if info["orientation_error_rad"] > np.deg2rad(_spec["max_near_error_deg"]):
        reasons.append("not_near")
    if (
        np.max(
            abs(
                env.data.ctrl[env.hand.actuator_ids]
                - env.data.qpos[env.hand.qpos_indices]
            )
        )
        > env.action_control["max_lead_rad"]
    ):
        reasons.append("command_lead")
    if (
        info["contacts"]["min_object_contact_distance_m"]
        < -env.config["reset_max_initial_penetration_m"]
    ):
        reasons.append("penetration")
    if not all(np.isfinite(getattr(env.data, name)).all() for name in ("qpos", "qvel")):
        reasons.append("nonfinite")
    audit = {
        "index": index,
        "seed": int(_base["seed"][index]),
        "valid": not reasons,
        "reasons": reasons,
        "error_deg": float(np.rad2deg(info["orientation_error_rad"])),
    }
    if reasons:
        return audit, None
    row = {
        name: getattr(env.data, name).copy()
        for name in ("qpos", "qvel", "qacc_warmstart", "ctrl")
    }
    row.update(
        state=observation["state"], target=frozen_goal, seed=_base["seed"][index]
    )
    return audit, row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    base_manifest = json.loads((a.base / "manifest.json").read_text())
    digest = hashlib.sha256((a.base / "bank.npz").read_bytes()).hexdigest()
    if digest != base_manifest["sha256"]:
        raise ValueError("Base bank hash mismatch")
    with np.load(a.base / "bank.npz") as loaded:
        base = {k: loaded[k].copy() for k in loaded.files}
    count = len(base["seed"])
    audit = []
    rows = []
    with ProcessPoolExecutor(
        max_workers=a.workers,
        initializer=initialize,
        initargs=(cfg, a.base / "bank.npz"),
    ) as pool:
        for record, row in pool.map(prepare, range(count), chunksize=8):
            audit.append(record)
            if row is not None:
                rows.append(row)
    (a.output / "attempts.json").write_text(json.dumps(audit, indent=2) + "\n")
    if len(rows) < cfg["curriculum"]["minimum_near_states"]:
        raise RuntimeError("Insufficient validated near starts; no silent resampling")
    arrays = {
        k: np.concatenate([base[k], np.asarray([r[k] for r in rows])]) for k in base
    }
    arrays["kind"] = np.concatenate(
        [np.zeros(count, dtype=np.int64), np.ones(len(rows), dtype=np.int64)]
    )
    np.savez(a.output / "bank.npz", **arrays)
    report = {
        "complete": True,
        "config": cfg,
        "count": len(arrays["seed"]),
        "full_count": count,
        "near_attempted": count,
        "near_valid": len(rows),
        "near_rejected": count - len(rows),
        "scope": "synthetic cube-symmetry near resets plus canonical 90deg starts; not expert demonstrations or a reachability proof",
        "base_sha256": digest,
        "sha256": hashlib.sha256((a.output / "bank.npz").read_bytes()).hexdigest(),
        "near_error_deg_range": [
            min(r["error_deg"] for r in audit if r["valid"]),
            max(r["error_deg"] for r in audit if r["valid"]),
        ],
        "metadata": run_metadata(),
    }
    (a.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
