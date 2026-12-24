"""Incremental command semantics, observable decoder state and canonical evaluation."""

import itertools

import mujoco
import numpy as np
import pytest
import yaml

from griprecover.envs.reorient_shaping import relative_rotation6d
from griprecover.envs.tasks import make_task
from griprecover.policies.joint_delta import decode_delta, delta_scale
from griprecover.robots.wuji import ROOT
from griprecover.training.reset_bank import cube_symmetry_near_start


def config():
    return yaml.safe_load(
        (ROOT / "configs/training/reorient90_gpu_delta_v2.yaml").read_text()
    )


def test_increment_accumulates_and_reverses_without_windup():
    control = config()["action_control"]
    q = np.zeros(20)
    target = q.copy()
    lower = q - 2
    upper = q + 2
    for _ in range(100):
        target = decode_delta(np.ones(20), target, q, lower, upper, 0.06, control)
    np.testing.assert_allclose(target, control["max_lead_rad"])
    target = decode_delta(-np.ones(20), target, q, lower, upper, 0.06, control)
    np.testing.assert_allclose(target, control["max_lead_rad"] - 0.06)
    assert delta_scale(np.pi / 2, control) == pytest.approx(0.06)
    assert delta_scale(0.0, control) == pytest.approx(0.015)


def test_zero_action_holds_command_and_full_reset_still_has_ninety_degree_goal():
    env = make_task(config())
    try:
        obs, info = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        assert abs(info["target_angle_rad"]) == pytest.approx(np.pi / 2)
        assert info["orientation_error_rad"] == pytest.approx(np.pi / 2)
        before = env.data.ctrl.copy()
        obs, _, _, _, info = env.step(np.zeros(20))
        np.testing.assert_allclose(env.data.ctrl, before, atol=1e-7)
        assert info["reset_kind"] == "full"
        assert obs["commanded_targets"].shape == (20,)
        assert obs["relative_rotation6d"].shape == (6,)
        assert env.config["hold"]["consecutive_stable_s"] == 1.0
        assert env.config["hold"]["orientation_tolerance_rad"] == pytest.approx(
            np.deg2rad(3)
        )
        assert env.config["hold"]["max_episode_s"] == 8.0
    finally:
        env.close()


def test_positive_command_moves_stored_target_and_observations_reveal_it():
    env = make_task(config())
    try:
        env.reset(seed=0)
        previous = env.data.ctrl[env.hand.actuator_ids].copy()
        obs, _, _, _, info = env.step(np.full(20, 0.5))
        target = env.data.ctrl[env.hand.actuator_ids]
        np.testing.assert_allclose(target - previous, 0.03, atol=1e-7)
        np.testing.assert_allclose(
            obs["commanded_targets"], env.hand.targets_to_action(target), atol=1e-7
        )
        np.testing.assert_array_equal(info["requested_action"], np.full(20, 0.5))
        np.testing.assert_allclose(
            info["executed_action"], obs["commanded_targets"], atol=1e-7
        )
    finally:
        env.close()


def test_rotation6d_matches_relative_rotation_matrix_and_sign_equivalence():
    rng = np.random.default_rng(4)
    for _ in range(20):
        q, t = rng.normal(size=(2, 4))
        q /= np.linalg.norm(q)
        t /= np.linalg.norm(t)
        rq, rt = np.zeros(9), np.zeros(9)
        mujoco.mju_quat2Mat(rq, q)
        mujoco.mju_quat2Mat(rt, t)
        expected = (rt.reshape(3, 3) @ rq.reshape(3, 3).T)[:, :2].T.flatten()
        np.testing.assert_allclose(relative_rotation6d(q, t), expected, atol=1e-12)
        np.testing.assert_allclose(relative_rotation6d(-q, t), expected, atol=1e-12)


def test_synthetic_near_reset_preserves_cube_geometry_and_frozen_goal():
    env = make_task(config())
    try:
        env.reset(seed=40000)
        goal = env.target_pose.copy()
        joints = env.data.qpos[env.hand.qpos_indices].copy()
        corners = (
            np.asarray(list(itertools.product([-1, 1], repeat=3)))
            * env.model.geom_size[env._object_geom]
        )

        def vertices():
            points = (
                corners @ env.data.xmat[env.object_body].reshape(3, 3).T
                + env.data.xpos[env.object_body]
            )
            return sorted(map(tuple, np.round(points, 9)))

        before = vertices()
        error = cube_symmetry_near_start(env)
        assert vertices() == before
        np.testing.assert_array_equal(env.target_pose, goal)
        np.testing.assert_array_equal(env.data.qpos[env.hand.qpos_indices], joints)
        assert np.rad2deg(error) < 25
        # Near initialization never carries an already-earned stable window.
        assert env.stable_steps == 0 and env.elapsed_steps == 0
    finally:
        env.close()


def test_incremental_contract_is_distinct_and_observation_has_86_values():
    pytest.importorskip("stable_baselines3")
    from griprecover.policies.ppo import interface_contract, policy_observation

    env = make_task(config())
    try:
        obs, _ = env.reset(seed=0)
        contract = interface_contract(env)
        assert policy_observation(obs).shape == (86,)
        assert contract["schema_version"] == 2
        assert contract["observation"]["dimensions"] == [53, 7, 20, 6]
        assert contract["action_decoder"]["mode"] == "joint_delta_v1"
    finally:
        env.close()
