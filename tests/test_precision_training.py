"""Precision shaping, failure accounting and success-preserving selection."""

import math
from copy import deepcopy

import numpy as np
import pytest
import yaml

from griprecover.envs.reorient_shaping import task_without_rewards, validate_shaping
from griprecover.envs.rewards import reorient_reward_values
from griprecover.envs.tasks import make_task
from griprecover.robots.wuji import ROOT
from griprecover.training.precision import (
    checkpoint_due,
    rank,
    safety_reasons,
    summarize,
)


def inputs(error):
    task = yaml.safe_load(
        (ROOT / "configs/tasks/reorient90_precision_v1.yaml").read_text()
    )
    return dict(
        progress=0.0,
        error=math.radians(error),
        action_change=0.0,
        angular_speed=0.0,
        stable=False,
        failed=False,
        success=False,
        dt=0.02,
        weights=task["reward"],
        adaptive=task["adaptive_reward"],
        shaping=task["reward_shaping"],
        position_error=0.01,
        contact_fingers=2,
        grasp_valid=True,
        collision_excess_force=0.0,
        tilt_rad=0.0,
        tilt_speed_sq=0.0,
    )


def test_precision_cost_is_monotone_bounded_and_wrong_goal_is_not_stable():
    values = []
    for angle in (0, 2.99, 3, 3.01, 5, 10, 90):
        total, terms = reorient_reward_values(**inputs(angle))
        values.append(terms["precision"])
        assert -0.2 <= terms["precision"] <= 0
        assert terms["stable"] == terms["level_near_goal"] == 0
        if angle >= 3:
            assert total < 0
    assert all(a >= b for a, b in zip(values, values[1:]))


def test_braking_only_penalizes_excess_speed_close_to_goal():
    for angle, expected in [(2.99, -0.04), (3, -0.04), (5, 0), (10, 0)]:
        _, terms = reorient_reward_values(**{**inputs(angle), "angular_speed": 0.5})
        assert terms["settling"] == pytest.approx(expected)
    _, terms = reorient_reward_values(
        **{**inputs(2), "angular_speed": 0.3, "stable": True}
    )
    assert (
        terms["settling"] == 0
        and terms["stable"] == 2
        and terms["level_near_goal"] == 0.05
    )


def test_tensor_precision_reward_matches_all_scalar_terms():
    torch = pytest.importorskip("torch")
    for angle in [2.99, 3, 3.01, 4, 5.01, 10]:
        kw = {**inputs(angle), "angular_speed": 0.5}
        ref, terms = reorient_reward_values(**kw)
        scalar_keys = {"weights", "adaptive", "shaping", "dt"}
        actual, tt = reorient_reward_values(
            **{k: v if k in scalar_keys else torch.tensor(v) for k, v in kw.items()},
            clip=torch.clamp,
        )
        assert float(actual) == pytest.approx(ref, abs=1e-6)
        for k in terms:
            assert float(tt[k]) == pytest.approx(terms[k], abs=1e-6)


def test_reward_transfer_preserves_physics_goals_success_and_actions():
    a = yaml.safe_load(
        (ROOT / "configs/tasks/reorient90_angle_priority_v1.yaml").read_text()
    )
    b = yaml.safe_load(
        (ROOT / "configs/tasks/reorient90_precision_v1.yaml").read_text()
    )
    assert task_without_rewards(a) == task_without_rewards(b)
    cfg = yaml.safe_load(
        (
            ROOT / "configs/training/reorient90_gpu_precision_a_protected.yaml"
        ).read_text()
    )
    envs = [
        make_task({**cfg, "task_config": f"configs/tasks/{n}.yaml"})
        for n in ["reorient90_angle_priority_v1", "reorient90_precision_v1"]
    ]
    try:
        for e in envs:
            e.reset(seed=0)
        for _ in range(8):
            results = [e.step(np.zeros(20)) for e in envs]
            np.testing.assert_array_equal(
                results[0][0]["state"], results[1][0]["state"]
            )
            assert results[0][2:4] == results[1][2:4]
            assert results[0][4]["is_stable"] == results[1][4]["is_stable"]
    finally:
        for e in envs:
            e.close()


def report():
    rows = []
    for seed, sign in [(1, 1), (2, -1)]:
        rows.append(
            dict(
                controller="ppo",
                seed=seed,
                reset_valid=True,
                is_success=False,
                target_angle_rad=sign * math.pi / 2,
                final_orientation_error_rad=0.2,
                outcome="time_limit",
                mujoco_warning_counts=[0] * 8,
                task_metrics=dict(
                    mean_displacement_m=0.01,
                    max_displacement_m=0.015,
                    fraction_beyond_20mm=0,
                    mean_contact_fingers=2,
                    fraction_under_2_contacts=0.1,
                    max_stable_duration_s=0.0,
                    steps_within_3deg=0,
                ),
            )
        )
    return dict(
        complete=True,
        evaluation_config={"deterministic": True},
        bundle="/bundle",
        bundle_manifest={"num_timesteps": 10},
        episodes=rows,
    )


def test_selection_keeps_failures_in_denominator_and_rejects_changed_goals():
    d = report()
    d["episodes"][1] = {
        "controller": "ppo",
        "seed": 2,
        "reset_valid": False,
        "is_success": False,
    }
    m = summarize(d, [1, 2], {"1": 1, "2": -1})
    assert m["attempts"] == 2 and m["initialized"] == 1 and m["failed_fraction"] == 0.5
    assert m["mean_error_deg"] > 90
    d = report()
    d["episodes"][0]["target_angle_rad"] = math.pi / 3
    with pytest.raises(ValueError, match="90deg"):
        summarize(d, [1, 2], {"1": 1, "2": -1})
    with pytest.raises(ValueError, match="mismatched"):
        summarize(report(), [1, 3], {"1": 1, "3": -1})


def test_real_success_outranks_lower_mean_error_and_safety_is_independent():
    base = summarize(report(), [1, 2], {"1": 1, "2": -1})
    succeeded = deepcopy(base)
    succeeded.update(successes=1, mean_error_deg=30, p95_error_deg=50)
    assert rank(succeeded) > rank(base)
    limits = dict(
        max_extra_mean_displacement_mm=2,
        max_extra_beyond20_fraction=0.01,
        max_extra_failed_fraction=0.03125,
    )
    assert not safety_reasons(succeeded, base, limits)
    succeeded["fraction_beyond_20mm"] = 0.2
    assert safety_reasons(succeeded, base, limits) == ["fraction_beyond_20mm"]


def test_checkpoint_interval_does_not_require_divisible_source_counter():
    source = 116883456
    assert source % 1048576 != 0
    assert not checkpoint_due(source + 15 * 65536, source, 1048576)
    assert checkpoint_due(source + 16 * 65536, source, 1048576)


def test_invalid_precision_scales_cannot_start_training():
    kw = inputs(10)
    bad = deepcopy(kw["shaping"])
    bad["precision"]["scales_deg"] = [0, 3]
    with pytest.raises(ValueError):
        validate_shaping(bad)


@pytest.mark.parametrize("unsafe_success", [False, True])
def test_queue_does_not_start_main_without_safe_full_start_success(
    tmp_path, monkeypatch, unsafe_success
):
    import json

    from griprecover.training import precision_queue

    split = tmp_path / "split.json"
    split.write_text(
        json.dumps(
            {
                "development_seeds": [1, 2],
                "development_direction_labels": [
                    {"seed": 1, "direction": 1},
                    {"seed": 2, "direction": -1},
                ],
            }
        )
    )
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(report()))
    plan = {
        "pilots": [{"name": "arm", "config": "must-not-be-opened.yaml"}],
        "precision_selection": {
            "evaluation_split": str(split),
            "baseline_evaluation": str(baseline),
            "limits": {
                "max_extra_mean_displacement_mm": 2,
                "max_extra_beyond20_fraction": 0.01,
                "max_extra_failed_fraction": 0.03125,
            },
        },
    }
    p = tmp_path / "arm/reorient_gpu_ppo/evaluation.json"
    p.parent.mkdir(parents=True)
    d = report()
    if unsafe_success:
        d["episodes"][0]["is_success"] = True
        d["episodes"][0]["task_metrics"]["fraction_beyond_20mm"] = 0.5
    p.write_text(json.dumps(d))
    monkeypatch.setattr(precision_queue, "valid_checkpoint", lambda _: True)
    events = []

    def forbidden(*_):
        raise AssertionError("Unauthorized main budget started")

    precision_queue.continue_precision(
        tmp_path, plan, forbidden, lambda **x: events.append(x)
    )
    assert events[-1]["state"] == "review_required"
    assert not json.loads((tmp_path / "pilot-comparison.json").read_text())["eligible"]


def test_main_budget_stays_bounded_on_retry_and_retains_successful_model(
    tmp_path, monkeypatch
):
    import json

    from griprecover.training import precision_queue

    split = tmp_path / "split.json"
    split.write_text(
        json.dumps(
            {
                "development_seeds": [1, 2],
                "final_seeds": [3, 4],
                "development_direction_labels": [
                    {"seed": 1, "direction": 1},
                    {"seed": 2, "direction": -1},
                ],
            }
        )
    )
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(report()))
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "num_envs": 1,
                "n_steps": 1,
                "seed": 23,
                "reset_mix": {"full": 0.5, "near": 0.3, "stalled": 0.2},
            }
        )
    )
    plan = {
        "pilots": [{"name": "arm", "config": str(cfg)}],
        "precision_selection": {
            "evaluation_split": str(split),
            "baseline_evaluation": str(baseline),
            "main_timesteps": 6,
            "phase_timesteps": 2,
            "limits": {
                "max_extra_mean_displacement_mm": 2,
                "max_extra_beyond20_fraction": 0.01,
                "max_extra_failed_fraction": 0.03125,
            },
        },
    }
    good = summarize(report(), [1, 2], {"1": 1, "2": -1})
    good["successes"] = 1
    worse = deepcopy(good)
    worse["successes"] = 0
    worse["mean_error_deg"] = 1
    monkeypatch.setattr(
        precision_queue,
        "candidates",
        lambda directory, *_: [deepcopy(good if directory.name == "arm" else worse)],
    )
    configs = []

    def run_job(name, path):
        c = yaml.safe_load(path.read_text())
        configs.append(c)
        assert len(configs) <= 3
        return {
            "jobs": [
                {
                    "result": {
                        "num_timesteps": c["target_global_timesteps"],
                        "source_timesteps": c["target_global_timesteps"] - 1,
                    }
                }
            ]
        }

    def evaluate(command, **_):
        Path = type(tmp_path)
        output = Path(command[command.index("--output") + 1])
        output.write_text(json.dumps({"complete": True, "summary": []}))

    monkeypatch.setattr(precision_queue.subprocess, "run", evaluate)
    events = []
    precision_queue.continue_precision(
        tmp_path, plan, run_job, lambda **x: events.append(x)
    )
    assert len(configs) == 3 and events[-1]["state"] == "completed"
    assert all(c["source_checkpoint"] == good["checkpoint"] for c in configs)
    assert configs[-1]["reset_mix"]["full"] == 1
    assert (
        json.loads((tmp_path / "main-progress.json").read_text())[
            "additional_steps_spent"
        ]
        == 6
    )
