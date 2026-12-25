"""Development-only checkpoint selection for an angle-weight continuation."""

import math
from copy import deepcopy


def assess_candidate(report, expected_seeds, position_tolerance_m):
    rows = [x for x in report.get("episodes", []) if x.get("controller") == "ppo"]
    reasons = []
    if not report.get("complete"):
        reasons.append("incomplete_evaluation")
    if report.get("evaluation_config", {}).get("deterministic") is not True:
        reasons.append("non_deterministic_evaluation")
    if len(rows) != len(expected_seeds) or sorted(
        x.get("seed", -1) for x in rows
    ) != sorted(expected_seeds):
        reasons.append("development_seed_mismatch")
    if not rows or not all(x.get("reset_valid") for x in rows):
        reasons.append("initialization_failure")
    if any(x.get("outcome") not in ("success", "time_limit") for x in rows):
        reasons.append("failed_episode")
    if any(any(x.get("mujoco_warning_counts", [])) for x in rows):
        reasons.append("numerical_warning")
    if any(
        not math.isclose(abs(x.get("target_angle_rad", 0)), math.pi / 2, abs_tol=1e-9)
        for x in rows
    ):
        reasons.append("not_ninety_degree_target")
    errors = [x.get("final_orientation_error_rad", float("nan")) for x in rows]
    metrics = [x.get("task_metrics", {}) for x in rows]
    maximum = max(
        (x.get("max_displacement_m", float("inf")) for x in metrics),
        default=float("inf"),
    )
    if (
        not math.isfinite(maximum)
        or maximum > position_tolerance_m
        or any(x.get("fraction_beyond_20mm", 1) != 0 for x in metrics)
    ):
        reasons.append("position_not_qualified")
    if not errors or not all(math.isfinite(x) for x in errors):
        reasons.append("nonfinite_error")
    return {
        "eligible": not reasons,
        "reasons": reasons,
        "checkpoint": report.get("bundle"),
        "step": report.get("bundle_manifest", {}).get("num_timesteps"),
        "attempts": len(rows),
        "successes": sum(bool(x.get("is_success")) for x in rows),
        "mean_final_error_deg": math.degrees(sum(errors) / len(errors))
        if errors and all(math.isfinite(x) for x in errors)
        else None,
        "maximum_displacement_m": maximum if math.isfinite(maximum) else None,
        "scope": "All development episodes and steps must satisfy the original position tolerance; no final-test selection",
    }


def choose_candidate(candidates):
    eligible = [x for x in candidates if x["eligible"]]
    if not eligible:
        raise ValueError(
            "No position-qualified development checkpoint; no silent relaxation"
        )
    return min(
        eligible,
        key=lambda x: (
            x["mean_final_error_deg"],
            x["maximum_displacement_m"],
            x["step"],
        ),
    )


def assert_angle_only_transfer(source, destination):
    expected = deepcopy(source)
    if expected["task_config"]["reorient"]["reward"]["orientation_error"] != 0.1:
        raise ValueError("Expected the original 0.1 angle-error weight")
    expected["task_config"]["reorient"]["reward"]["orientation_error"] = 0.2
    if expected != destination:
        raise ValueError("Only the angle-error reward weight may change")
