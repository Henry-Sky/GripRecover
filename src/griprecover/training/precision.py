"""Full-start development selection, including failures in every denominator."""

import math

import numpy as np


def summarize(report, seeds, directions):
    rows = [r for r in report.get("episodes", []) if r["controller"] == "ppo"]
    if (
        not report.get("complete")
        or not report.get("evaluation_config", {}).get("deterministic")
        or sorted(r["seed"] for r in rows) != sorted(seeds)
        or len(rows) != len(set(seeds))
    ):
        raise ValueError("Incomplete or mismatched full-start development evaluation")
    angles, distances, over, contacts, under = [], [], [], [], []
    groups = {"positive": [0, 0], "negative": [0, 0]}
    failed = warnings = initialized = entered = 0
    max_position = max_stable = 0.0
    for row in rows:
        sign = int(directions[str(row["seed"])])
        group = groups["positive" if sign > 0 else "negative"]
        group[1] += 1
        group[0] += int(row["is_success"])
        if not row["reset_valid"]:
            failed += 1
            angles.append(180.0)
            distances.append(150.0)
            over.append(1.0)
            contacts.append(0.0)
            under.append(1.0)
            max_position = max(max_position, 150.0)
            continue
        initialized += 1
        target = row["target_angle_rad"]
        if (
            not math.isclose(abs(target), math.pi / 2, abs_tol=1e-8)
            or target * sign <= 0
        ):
            raise ValueError("Original 90deg direction contract changed")
        metrics = row["task_metrics"]
        angles.append(math.degrees(row["final_orientation_error_rad"]))
        distances.append(1000 * metrics["mean_displacement_m"])
        over.append(metrics["fraction_beyond_20mm"])
        contacts.append(metrics["mean_contact_fingers"])
        under.append(metrics["fraction_under_2_contacts"])
        max_position = max(max_position, 1000 * metrics["max_displacement_m"])
        max_stable = max(max_stable, metrics["max_stable_duration_s"])
        entered += int(metrics["steps_within_3deg"] > 0)
        warnings += sum(row["mujoco_warning_counts"])
        failed += row["outcome"] not in ("success", "time_limit")
    if any(count == 0 for _, count in groups.values()):
        raise ValueError("Both target directions must be present")
    return {
        "checkpoint": report["bundle"],
        "steps": report["bundle_manifest"]["num_timesteps"],
        "attempts": len(rows),
        "initialized": initialized,
        "successes": sum(r["is_success"] for r in rows),
        "directions": {
            k: {"successes": a, "attempts": b} for k, (a, b) in groups.items()
        },
        "worst_direction_success_rate": min(a / b for a, b in groups.values()),
        "mean_error_deg": float(np.mean(angles)),
        "p95_error_deg": float(np.quantile(angles, 0.95)),
        "mean_displacement_mm": float(np.mean(distances)),
        "max_displacement_mm": max_position,
        "fraction_beyond_20mm": float(np.mean(over)),
        "mean_contact_fingers": float(np.mean(contacts)),
        "fraction_under_2_contacts": float(np.mean(under)),
        "failed_fraction": failed / len(rows),
        "warnings": warnings,
        "episodes_entering_3deg": entered,
        "max_stable_duration_s": max_stable,
    }


def rank(metrics):
    return (
        metrics["successes"],
        metrics["worst_direction_success_rate"],
        -metrics["p95_error_deg"],
        -metrics["mean_error_deg"],
        -metrics["fraction_beyond_20mm"],
    )


def safety_reasons(metrics, baseline, limits):
    reasons = []
    for key, allowance in (
        ("mean_displacement_mm", limits["max_extra_mean_displacement_mm"]),
        ("fraction_beyond_20mm", limits["max_extra_beyond20_fraction"]),
        ("failed_fraction", limits["max_extra_failed_fraction"]),
    ):
        if metrics[key] > baseline[key] + allowance:
            reasons.append(key)
    if metrics["warnings"]:
        reasons.append("numerical_warnings")
    return reasons


def checkpoint_due(current, previous, interval):
    return current - previous >= interval
