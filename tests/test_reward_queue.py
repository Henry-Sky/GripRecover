"""The long continuation must stop when short-pilot evidence regresses badly."""

import json
import runpy

from griprecover.robots.wuji import ROOT

comparison = runpy.run_path(str(ROOT / "scripts/run_contact_position_queue.py"))[
    "comparison"
]


def test_long_budget_gate_rejects_orientation_and_displacement_regression(tmp_path):
    names = ["baseline", "combined", "contact", "position"]
    limits = dict(
        max_error_deg=30,
        error_ratio=2,
        max_failed_fraction=0.25,
        max_extra_displacement_mm=10,
    )
    for name in names:
        p = tmp_path / name / "reorient_gpu_ppo/evaluation.json"
        p.parent.mkdir(parents=True)
        row = dict(
            controller="ppo",
            reset_valid=True,
            is_success=False,
            outcome="time_limit",
            mujoco_warning_counts=[0] * 8,
            final_orientation_error_rad=0.2,
            task_metrics=dict(
                mean_displacement_m=0.01,
                fraction_under_2_contacts=0.1,
                mean_contact_fingers=2.0,
            ),
        )
        p.write_text(json.dumps(dict(complete=True, episodes=[row])))
    assert comparison(tmp_path, names, limits)["passed"]
    p = tmp_path / "combined/reorient_gpu_ppo/evaluation.json"
    d = json.loads(p.read_text())
    d["episodes"][0]["final_orientation_error_rad"] = 1.0
    d["episodes"][0]["task_metrics"]["mean_displacement_m"] = 0.04
    p.write_text(json.dumps(d))
    gate = comparison(tmp_path, names, limits)
    assert not gate["passed"]
    assert set(gate["reasons"]) == {
        "large_orientation_regression",
        "large_displacement_regression",
    }
