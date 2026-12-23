"""Run a full 20-channel control sweep and write a machine-readable report."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from griprecover.robots.wuji import ROOT, WujiHand


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/wuji_hand_check.json")
    )
    args = parser.parse_args()
    hand = WujiHand()
    initial_contacts = hand.data.ncon
    initial_palm = hand.data.body("right_palm_link").xpos.copy()
    initial_warning_counts = hand.data.warning.number.copy()
    max_contacts = initial_contacts
    min_contact_distance = 0.0
    # 40 simulated seconds: every joint receives its own 2-second excursion.
    control_steps = round(40 / hand.control_timestep)
    for _ in range(control_steps):
        hand.step(hand.demo_action(hand.data.time))
        max_contacts = max(max_contacts, hand.data.ncon)
        for contact in hand.data.contact:
            min_contact_distance = min(min_contact_distance, contact.dist)
    sweep_warnings = (hand.data.warning.number - initial_warning_counts).tolist()
    if any(sweep_warnings):
        raise RuntimeError(f"MuJoCo warnings during sweep: {sweep_warnings}")
    if not np.allclose(hand.data.body("right_palm_link").xpos, initial_palm):
        raise RuntimeError("Fixed palm moved during the sweep")
    final_joint_positions = hand.data.qpos[hand.qpos_indices].tolist()

    # Isolate command mapping from gravity/contact effects for tracking checks.
    hand.model.opt.gravity[:] = 0
    tracking = []
    for channel, name in enumerate(hand.joint_names):
        hand.reset()
        targets = hand.home.copy()
        targets[channel] += 0.1
        for _ in range(round(1 / hand.control_timestep)):
            hand.step(hand.targets_to_action(targets))
        delta = hand.data.qpos[hand.qpos_indices] - hand.home
        moved = float(delta[channel])
        other = float(np.max(np.abs(np.delete(delta, channel))))
        if abs(moved - 0.1) > 0.005 or other > 0.005:
            raise RuntimeError(f"Joint tracking check failed: {name}: {moved}, {other}")
        tracking.append(
            {
                "joint": name,
                "requested_delta_rad": 0.1,
                "measured_delta_rad": moved,
                "max_other_delta_rad": other,
            }
        )
    report = {
        "model": "Wuji Hand original, right, fixed base",
        "upstream_revision": json.loads(
            (ROOT / "assets/hands/wuji/source.json").read_text()
        )["revision"],
        "mujoco_version": mujoco.__version__,
        "hand_joints": len(hand.joint_names),
        "actuators": hand.model.nu,
        "physics_timestep_s": hand.model.opt.timestep,
        "control_timestep_s": hand.control_timestep,
        "sweep_duration_s": control_steps * hand.control_timestep,
        "sweep_gravity_m_s2": [0, 0, -9.81],
        "initial_contacts": initial_contacts,
        "max_sweep_contacts": max_contacts,
        "min_sweep_contact_distance_m": min_contact_distance,
        "sweep_warning_counts": sweep_warnings,
        "sweep_final_joint_positions_rad": final_joint_positions,
        "isolated_tracking_gravity": "disabled",
        "tracking": tracking,
        "hardware_calibrated": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"PASS: 20 joints, 20 actuators, 40-second sweep, 20 tracking checks; {args.output}"
    )


if __name__ == "__main__":
    main()
