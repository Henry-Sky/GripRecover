"""Verify actual target reaching through bounded joint commands from a fresh reset."""

import numpy as np
import pytest

from griprecover.envs.orientation import orientation_metrics
from griprecover.envs.reorient import ReorientEnv
from griprecover.policies.reorient_replay import ReorientReplay


def test_replay_reaches_original_goal_through_physics():
    env = ReorientEnv()
    env.reset(seed=0)
    controller = ReorientReplay(env, seed=0)
    goal = env.target_pose.copy()
    initial = env.initial_pose[3:].copy()
    while True:
        action = controller.action(env.elapsed_steps)
        assert np.all(np.abs(action) <= 1.0)
        _, _, terminated, truncated, info = env.step(action)
        np.testing.assert_array_equal(env.target_pose, goal)
        assert not np.any(env.data.xfrc_applied)
        assert not np.any(env.data.qfrc_applied)
        if terminated or truncated:
            break
    assert terminated and not truncated and info["is_success"]
    assert not info["failed"] and not any(env.data.warning.number)
    assert info["stable_duration_s"] >= 1.0
    assert info["orientation_error_rad"] <= np.deg2rad(3)
    rotation, _ = orientation_metrics(
        env._object_state()[1], initial, np.zeros(3), "full"
    )
    assert rotation >= abs(env.target_angle_rad) - np.deg2rad(3)
    env.close()


def test_replay_rejects_an_unverified_seed():
    env = ReorientEnv()
    env.reset(seed=1)
    with pytest.raises(ValueError, match="configured seed"):
        ReorientReplay(env, seed=1)
    env.close()
