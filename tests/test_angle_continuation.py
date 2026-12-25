"""Selection must use complete development episodes and preserve all task semantics."""

import json
import math
from copy import deepcopy

import numpy as np
import pytest
import yaml

from griprecover.envs.rewards import reorient_reward_values
from griprecover.envs.tasks import make_task
from griprecover.robots.wuji import ROOT
from griprecover.training.angle_continuation import (
    assert_angle_only_transfer,
    assess_candidate,
    choose_candidate,
)


def evaluation(step, error, maximum):
    return {
        "complete": True,
        "bundle": f"/checkpoints/step_{step}",
        "bundle_manifest": {"num_timesteps": step},
        "evaluation_config": {"deterministic": True},
        "episodes": [
            dict(
                controller="ppo",
                seed=seed,
                reset_valid=True,
                is_success=False,
                outcome="time_limit",
                target_angle_rad=math.pi / 2,
                final_orientation_error_rad=math.radians(error),
                mujoco_warning_counts=[0] * 8,
                task_metrics=dict(max_displacement_m=maximum, fraction_beyond_20mm=0.0),
            )
            for seed in [0, 1000, 1001, 1002]
        ],
    }


def test_selection_rejects_bad_peak_even_with_good_mean_and_keeps_attempts():
    report = evaluation(10, 5, 0.025)
    for row in report["episodes"]:
        row["task_metrics"]["mean_displacement_m"] = 0.005
    bad = assess_candidate(report, [0, 1000, 1001, 1002], 0.02)
    assert bad["attempts"] == 4 and not bad["eligible"]
    good = assess_candidate(evaluation(20, 30, 0.019), [0, 1000, 1001, 1002], 0.02)
    assert choose_candidate([bad, good])["step"] == 20
    with pytest.raises(ValueError, match="No position-qualified"):
        choose_candidate([bad])


def test_selection_rejects_final_seeds_incomplete_and_invalid_initialization():
    seeds = [0, 1000, 1001, 1002]
    report = evaluation(10, 5, 0.01)
    report["episodes"][0]["seed"] = 22000
    assert (
        "development_seed_mismatch" in assess_candidate(report, seeds, 0.02)["reasons"]
    )
    report = evaluation(10, 5, 0.01)
    report["complete"] = False
    assert not assess_candidate(report, seeds, 0.02)["eligible"]
    report = evaluation(10, 5, 0.01)
    report["episodes"][0]["reset_valid"] = False
    assert not assess_candidate(report, seeds, 0.02)["eligible"]
    report = evaluation(10, 5, 0.01)
    report["episodes"][0]["target_angle_rad"] = math.pi / 4
    assert not assess_candidate(report, seeds, 0.02)["eligible"]


def test_selection_prefers_small_angle_among_position_qualified_only():
    candidates = [
        assess_candidate(evaluation(step, error, 0.019), [0, 1000, 1001, 1002], 0.02)
        for step, error in [(10, 30), (20, 15), (30, 44)]
    ]
    assert choose_candidate(candidates)["step"] == 20


def test_transfer_changes_only_angle_penalty_and_keeps_physics_observations():
    base = yaml.safe_load(
        (ROOT / "configs/training/reorient90_gpu_support_main.yaml").read_text()
    )
    cfg = yaml.safe_load(
        (ROOT / "configs/training/reorient90_gpu_angle_priority.yaml").read_text()
    )
    from griprecover.policies.ppo import interface_contract

    old, new = make_task(base), make_task(cfg)
    try:
        a, b = interface_contract(old), interface_contract(new)
        assert_angle_only_transfer(a, b)
        bad = deepcopy(b)
        bad["task_config"]["hold"]["position_tolerance_m"] = 0.03
        with pytest.raises(ValueError, match="Only the angle"):
            assert_angle_only_transfer(a, bad)
        old.reset(seed=0)
        new.reset(seed=0)
        for _ in range(20):
            ao, ar, at, ax, ai = old.step(np.zeros(20))
            bo, br, bt, bx, bi = new.step(np.zeros(20))
            for key in ao:
                np.testing.assert_array_equal(ao[key], bo[key])
            assert (at, ax) == (bt, bx)
            assert br - ar == pytest.approx(-0.1 * ai["orientation_error_rad"])
            assert (
                bi["reward_terms"]["object_displacement"]
                == ai["reward_terms"]["object_displacement"]
            )
    finally:
        old.close()
        new.close()


def test_angle_only_reward_tensor_matches_cpu_at_large_and_small_errors():
    torch = pytest.importorskip("torch")
    task = yaml.safe_load(
        (ROOT / "configs/tasks/reorient90_angle_priority_v1.yaml").read_text()
    )
    values = dict(
        progress=0.001,
        error=0.02,
        action_change=0.0,
        angular_speed=0.1,
        stable=False,
        failed=False,
        success=False,
        collision_excess_force=0.0,
        tilt_rad=0.01,
        tilt_speed_sq=0.01,
        grasp_valid=True,
        position_error=0.01,
        contact_fingers=2,
    )
    common = dict(
        dt=0.02,
        weights=task["reward"],
        adaptive=task["adaptive_reward"],
        shaping=task["reward_shaping"],
    )
    for error in [0.02, 0.5, math.pi / 2]:
        scalar, _ = reorient_reward_values(**{**values, "error": error}, **common)
        tensor, _ = reorient_reward_values(
            **{k: torch.tensor(v) for k, v in {**values, "error": error}.items()},
            **common,
            clip=torch.clamp,
        )
        assert float(tensor) == pytest.approx(scalar, abs=1e-6)


@pytest.mark.parametrize("steps,complete", [(50331648, True), (71303168, False)])
def test_guard_requires_completed_71m_evaluation_before_continuation(
    tmp_path, steps, complete
):
    pytest.importorskip("stable_baselines3")
    from griprecover.training.gpu_guardian import GPUGuardian

    (tmp_path / "status.json").write_text(json.dumps({"state": "completed"}))
    folder = tmp_path / "reorient_gpu_ppo"
    folder.mkdir()
    (folder / "evaluation.json").write_text(
        json.dumps({"complete": complete, "bundle_manifest": {"num_timesteps": steps}})
    )
    guard = GPUGuardian.__new__(GPUGuardian)
    guard.cfg = {
        "required_completed_run": str(tmp_path),
        "required_completed_timesteps": 71303168,
    }
    with pytest.raises(ValueError, match="required previous"):
        guard._run()
