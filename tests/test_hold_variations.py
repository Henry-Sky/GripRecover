"""Primitive geometry, symmetry, randomization and evaluation denominator checks."""

import copy

import mujoco
import numpy as np
import pytest
import yaml

from griprecover.envs.hold import DEFAULT_CONFIG, HoldEnv, HoldResetError
from griprecover.envs.orientation import orientation_metrics
from griprecover.evaluation.hold import evaluate, load_evaluation, summarize


@pytest.mark.parametrize(
    "name,geom",
    [
        ("cube", mujoco.mjtGeom.mjGEOM_BOX),
        ("cylinder", mujoco.mjtGeom.mjGEOM_CYLINDER),
        ("sphere", mujoco.mjtGeom.mjGEOM_SPHERE),
    ],
)
def test_free_primitive_grasp(name, geom):
    env = HoldEnv(object_name=name)
    obs, info = env.reset(seed=0)
    assert env.model.geom_type[env._object_geom] == geom
    assert env.model.nq == 27 and env.model.nu == 20 and env.model.neq == 0
    assert env.observation_space.contains(obs)
    assert info["is_stable"] and info["contact_fingers"] >= 2
    for _ in range(150):
        obs, _, terminated, truncated, info = env.step(env.reference_action)
    assert terminated and not truncated and info["is_success"]
    assert not env.data.warning.number.any()


def test_cylinder_axial_spin_and_axis_reversal_are_equivalent():
    identity = np.array([1.0, 0, 0, 0])
    axial_spin = np.array([np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
    reversal = np.array([0.0, 1, 0, 0])
    for q in (identity, axial_spin, reversal):
        angle, speed = orientation_metrics(q, identity, np.array([0.0, 0, 2]), "axis")
        assert angle == pytest.approx(0, abs=1e-7)
        assert speed == pytest.approx(0, abs=1e-7)
    tilted = np.array([np.cos(0.1), 0, np.sin(0.1), 0])
    angle, speed = orientation_metrics(
        tilted, identity, np.array([0.0, 0.3, 0]), "axis"
    )
    assert angle == pytest.approx(0.2)
    assert speed == pytest.approx(0.3)


def test_sphere_rotation_has_no_hold_orientation_cost():
    angle, speed = orientation_metrics(
        np.array([0.0, 1, 0, 0]),
        np.array([1.0, 0, 0, 0]),
        np.array([1.0, 2, 3]),
        "none",
    )
    assert angle == 0 and speed == 0
    angle, _ = orientation_metrics(
        np.array([0.0, 1, 0, 0]), np.array([1.0, 0, 0, 0]), np.zeros(3), "full"
    )
    assert angle == pytest.approx(np.pi)


def test_randomized_mass_inertia_and_friction_do_not_accumulate():
    env = HoldEnv(variation="physics")
    first, info = env.reset(seed=100)
    mass = env.model.body_mass[env.object_body]
    inertia = env.model.body_inertia[env.object_body].copy()
    friction = env.model.geom_friction[env._object_geom].copy()
    assert 0.04 <= mass <= 0.06
    np.testing.assert_allclose(inertia / env._nominal_inertia, mass / 0.05)
    assert 0.8 <= friction[0] <= 1.2
    assert info["reset_parameters"]["mass_kg"] == mass
    env.reset(seed=101)
    second, _ = env.reset(seed=100)
    assert env.model.body_mass[env.object_body] == mass
    np.testing.assert_array_equal(env.model.body_inertia[env.object_body], inertia)
    np.testing.assert_array_equal(env.model.geom_friction[env._object_geom], friction)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])


def test_low_friction_reaches_actual_contact_constraints():
    env = HoldEnv()
    env.reset(seed=0)
    env.model.geom_friction[env._object_geom, 0] = 0.8
    mujoco.mj_forward(env.model, env.data)
    contacts = [c for c in env.data.contact if env._object_geom in c.geom]
    assert contacts
    for contact in contacts:
        assert contact.friction[0] == pytest.approx(0.8)


def test_invalid_spawn_is_structured_reset_failure(tmp_path):
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    grasp = {
        "initial_position_palm_m": [0.0, 0, 0.04],
        "initial_quaternion_world_wxyz": [1.0, 0, 0, 0],
        "position_rad": [0.9, 0.45, 0.8, 0.8] + [1.0, 0, 1.0, 1.0] * 4,
    }
    grasp_path = tmp_path / "grasp.yaml"
    grasp_path.write_text(yaml.safe_dump(grasp))
    config["grasp_profiles"]["cube"] = str(grasp_path)
    task_path = tmp_path / "hold.yaml"
    task_path.write_text(yaml.safe_dump(config))
    env = HoldEnv(task_path)
    with pytest.raises(HoldResetError) as error:
        env.reset(seed=0)
    assert error.value.reason == "initial_penetration"
    with pytest.raises(RuntimeError, match="reset"):
        env.step(env.reference_action)


def test_summary_keeps_failed_initializations_in_denominator():
    identity = {"object": "sphere", "variation": "combined", "controller": "fixed"}
    valid = {
        **identity,
        "reset_valid": True,
        "is_success": True,
        "outcome": "success",
        "max_position_error_m": 0.001,
        "control_wall_time_s": 0.03,
        "steps": 150,
    }
    invalid = {
        **identity,
        "reset_valid": False,
        "is_success": False,
        "outcome": "reset_failure",
    }
    summary = summarize([valid, invalid])[0]
    assert summary["attempted"] == 2 and summary["initialized"] == 1
    assert summary["success_rate_all_attempts"] == 0.5
    assert summary["success_rate_initialized"] == 1
    empty = summarize([invalid])[0]
    assert empty["success_rate_all_attempts"] == 0
    assert empty["success_rate_initialized"] is None


def test_matched_controller_comparison(tmp_path):
    config = copy.deepcopy(load_evaluation())
    config.update(
        objects=["cube"], variations=["nominal"], seeds={"start": 100, "count": 1}
    )
    report = evaluate(config, tmp_path / "report.json", progress=lambda *a, **k: None)
    assert report["complete"]
    assert len(report["episodes"]) == 3
    assert len({row["initial_state_fingerprint"] for row in report["episodes"]}) == 1
    fixed, opened, random = report["episodes"]
    assert fixed["is_success"]
    assert not opened["is_success"] and not random["is_success"]
