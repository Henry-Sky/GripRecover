"""Contact/translation trade-offs, tensor parity and unchanged task dynamics."""

from copy import deepcopy

import numpy as np
import pytest
import yaml

from griprecover.envs.reorient_shaping import validate_shaping
from griprecover.envs.rewards import reorient_reward_values
from griprecover.envs.tasks import make_task
from griprecover.robots.wuji import ROOT


def inputs():
    cfg = yaml.safe_load(
        (ROOT / "configs/tasks/reorient90_contact_position_v1.yaml").read_text()
    )
    return dict(
        progress=0.0,
        error=np.pi / 2,
        action_change=0.0,
        angular_speed=0.0,
        stable=False,
        failed=False,
        success=False,
        dt=0.02,
        weights=cfg["reward"],
        adaptive=cfg["adaptive_reward"],
        shaping=cfg["reward_shaping"],
        position_error=0.0,
        contact_fingers=2,
        collision_excess_force=0.0,
        tilt_rad=0.0,
        tilt_speed_sq=0.0,
        grasp_valid=True,
    )


def test_contact_caps_at_two_and_does_not_reward_failed_or_displaced_states():
    kw = inputs()
    for n, expected in [(0, -0.05), (1, -0.02), (2, 0.01), (5, 0.01)]:
        total, terms = reorient_reward_values(**{**kw, "contact_fingers": n})
        assert terms["object_contact"] + terms["contact_deficit"] == pytest.approx(
            expected
        )
        assert total < 0  # Stationary 90deg error remains unrewarding.
    for changed in [{"failed": True}, {"position_error": 0.021}]:
        _, terms = reorient_reward_values(**{**kw, **changed})
        assert terms["object_contact"] == 0


def test_displacement_deadband_and_bounded_quadratic_cost():
    kw = inputs()
    for d, expected in [
        (0.0, 0),
        (0.005, 0),
        (0.01, -0.0125),
        (0.02, -0.1125),
        (0.025, -0.2),
        (10, -0.2),
    ]:
        _, terms = reorient_reward_values(**{**kw, "position_error": d})
        assert terms["object_displacement"] == pytest.approx(expected)
    with pytest.raises(ValueError, match="measured inputs"):
        reorient_reward_values(**{**kw, "contact_fingers": None})
    bad = deepcopy(kw["shaping"])
    bad["contact_position"]["position_scale_m"] = 0
    with pytest.raises(ValueError):
        validate_shaping(bad)


def test_batched_torch_matches_scalar_at_reward_boundaries():
    torch = pytest.importorskip("torch")
    kw = inputs()
    rows = [
        (0.0, 0, False),
        (0.005, 1, False),
        (0.01, 2, False),
        (0.02, 5, False),
        (0.021, 2, False),
        (0.03, 2, True),
    ]
    tensor_kw = {
        k: torch.tensor([v] * len(rows))
        for k, v in kw.items()
        if k
        not in (
            "dt",
            "weights",
            "adaptive",
            "shaping",
            "position_error",
            "contact_fingers",
            "failed",
        )
    }
    tensor_kw.update(
        position_error=torch.tensor([x[0] for x in rows]),
        contact_fingers=torch.tensor([x[1] for x in rows]),
        failed=torch.tensor([x[2] for x in rows]),
    )
    common = {k: kw[k] for k in ("dt", "weights", "adaptive", "shaping")}
    total, terms = reorient_reward_values(**tensor_kw, **common, clip=torch.clamp)
    for i, (d, n, failed) in enumerate(rows):
        expected, scalar = reorient_reward_values(
            **{**kw, "position_error": d, "contact_fingers": n, "failed": failed}
        )
        assert float(total[i]) == pytest.approx(expected, abs=1e-5)
        for key in ("object_contact", "contact_deficit", "object_displacement"):
            assert float(terms[key][i]) == pytest.approx(scalar[key], abs=1e-6)


def test_reward_variants_preserve_canonical_physics_observations_and_success():
    base = yaml.safe_load(
        (ROOT / "configs/training/reorient90_gpu_delta_v2.yaml").read_text()
    )
    envs = [
        make_task({**base, "task_config": path})
        for path in (
            "configs/tasks/reorient90_shaping_v1.yaml",
            "configs/tasks/reorient90_contact_v1.yaml",
            "configs/tasks/reorient90_position_v1.yaml",
            "configs/tasks/reorient90_contact_position_v1.yaml",
            "configs/tasks/reorient90_position_light_v1.yaml",
            "configs/tasks/reorient90_rebalanced_v1.yaml",
        )
    ]
    try:
        for e in envs:
            _, info = e.reset(seed=0)
            assert abs(info["target_angle_rad"]) == pytest.approx(np.pi / 2)
            assert e.config["hold"]["required_contact_fingers"] == 2
            assert e.config["hold"]["consecutive_stable_s"] == 1
            assert e.config["hold"]["max_episode_s"] == 8
        for _ in range(20):
            values = [e.step(np.full(20, 0.01)) for e in envs]
            for obs, _, term, trunc, _ in values[1:]:
                for key in obs:
                    np.testing.assert_array_equal(obs[key], values[0][0][key])
                assert (term, trunc) == values[0][2:4]
    finally:
        for e in envs:
            e.close()


def test_rebalanced_gates_restore_contact_without_early_level_bonus():
    old = inputs()
    shaping = yaml.safe_load(
        (ROOT / "configs/tasks/reorient90_rebalanced_v1.yaml").read_text()
    )["reward_shaping"]
    validate_shaping(shaping)
    values = {**old, "shaping": shaping, "error": 0.02, "position_error": 0.025}
    _, terms = reorient_reward_values(**values)
    assert terms["object_contact"] == pytest.approx(0.01)
    assert terms["object_displacement"] == pytest.approx(-0.04)
    assert terms["level_near_goal"] == 0
    _, legacy = reorient_reward_values(**{**values, "shaping": old["shaping"]})
    assert legacy["object_contact"] == 0
    assert legacy["level_near_goal"] == pytest.approx(0.05)
    _, failed = reorient_reward_values(**{**values, "failed": True})
    assert failed["object_contact"] == failed["level_near_goal"] == 0
    _, stable = reorient_reward_values(
        **{**values, "position_error": 0.01, "stable": True}
    )
    assert stable["level_near_goal"] == pytest.approx(0.05)
    _, wrong_angle = reorient_reward_values(
        **{**values, "error": np.deg2rad(4), "position_error": 0.01}
    )
    assert wrong_angle["level_near_goal"] == 0
    with pytest.raises(ValueError, match="gates"):
        validate_shaping({**shaping, "level_bonus_gate": "angle_only"})


def test_rebalanced_batched_reward_matches_scalar_for_joint_stability_cases():
    torch = pytest.importorskip("torch")
    kw = inputs()
    kw["shaping"] = yaml.safe_load(
        (ROOT / "configs/tasks/reorient90_rebalanced_v1.yaml").read_text()
    )["reward_shaping"]
    rows = [
        dict(position_error=0.025, contact_fingers=2, stable=False, failed=False),
        dict(position_error=0.01, contact_fingers=2, stable=True, failed=False),
        dict(position_error=0.01, contact_fingers=1, stable=False, failed=False),
        dict(position_error=0.025, contact_fingers=5, stable=False, failed=True),
    ]
    kw["error"] = 0.02
    common = {k: kw[k] for k in ("dt", "weights", "adaptive", "shaping")}
    tensors = {
        k: torch.tensor([{**kw, **row}[k] for row in rows])
        for k in kw
        if k not in common
    }
    total, terms = reorient_reward_values(**tensors, **common, clip=torch.clamp)
    for i, row in enumerate(rows):
        expected, scalar = reorient_reward_values(**{**kw, **row})
        assert float(total[i]) == pytest.approx(expected, abs=1e-5)
        for key in (
            "object_contact",
            "contact_deficit",
            "object_displacement",
            "level_near_goal",
        ):
            assert float(terms[key][i]) == pytest.approx(scalar[key], abs=1e-6)
