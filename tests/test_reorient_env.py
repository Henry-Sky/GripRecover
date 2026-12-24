"""Check nontrivial goals, reproducibility, dwell and failure semantics."""

import mujoco
import numpy as np
import pytest

from griprecover.envs.reorient import ReorientEnv
from griprecover.robots.wuji import ROOT


def test_ninety_degree_goal_changes_target_without_teleporting_object():
    env = ReorientEnv(ROOT / "configs/tasks/reorient90.yaml")
    for seed in (0, 1, 2):
        obs, info = env.reset(seed=seed)
        assert abs(info["target_angle_rad"]) == pytest.approx(np.pi / 2)
        assert info["orientation_error_rad"] == pytest.approx(np.pi / 2)
        np.testing.assert_allclose(obs["state"][43:47], env.initial_pose[3:], atol=1e-7)
        assert env.config["hold"]["consecutive_stable_s"] == 1
    env.close()


def test_adaptive_reward_encourages_progress_far_and_settling_near():
    from griprecover.envs.rewards import reorient_reward

    env = ReorientEnv(ROOT / "configs/tasks/reorient90.yaml")
    cfg = env.reorient_config
    assert cfg["reward"]["failure"] > (np.pi * cfg["reward"]["orientation_error"] * 400)

    def reward(error, progress=0.0, change=0.0, speed=0.0):
        return reorient_reward(
            progress=progress,
            error=np.deg2rad(error),
            action_change=change,
            angular_speed=speed,
            stable=False,
            failed=False,
            success=False,
            dt=0.02,
            weights=cfg["reward"],
            adaptive=cfg["adaptive_reward"],
        )[0]

    assert reward(90, 0.02) > reward(90) > reward(90, -0.02)
    assert reward(90, change=1) < reward(90)  # No free reward for moving joints.
    far_cost = reward(90) - reward(90, change=1)
    near_cost = reward(2) - reward(2, change=1)
    assert near_cost > 50 * far_cost
    assert reward(2, speed=0) > reward(2, speed=1)
    env.close()


def test_goal_is_nontrivial_and_reset_does_not_teleport_object():
    env = ReorientEnv()
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert abs(info["target_angle_rad"]) >= np.deg2rad(15)
    assert info["orientation_error_rad"] == pytest.approx(abs(info["target_angle_rad"]))
    assert not info["is_stable"] and not info["is_success"]
    np.testing.assert_allclose(env._object_state()[1], env.initial_pose[3:])
    np.testing.assert_allclose(obs["target_pose"][:3], obs["state"][40:43])


def test_goal_sampling_is_reproducible():
    env = ReorientEnv()
    first, _ = env.reset(seed=3)
    env.step(env.reference_action)
    second, _ = env.reset(seed=3)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    third, _ = env.reset(seed=4)
    assert not np.array_equal(first["target_pose"], third["target_pose"])


def test_stationary_grasp_does_not_get_hold_success_early():
    env = ReorientEnv()
    env.reset(seed=0)
    for _ in range(50):
        _, reward, terminated, truncated, info = env.step(env.reference_action)
        assert np.isfinite(reward)
        assert not terminated and not truncated and not info["is_success"]
    assert info["stable_duration_s"] == 0


def test_goal_dwell_uses_reorient_window():
    env = ReorientEnv()
    env.reset(seed=0)
    # Diagnostic achieved-goal case: change only the goal, never the physical object.
    # Let the reference controller reach a quieter physical state first.
    for _ in range(100):
        env.hand.step(env.reference_action)
    mujoco.mj_forward(env.model, env.data)
    position, quaternion, _ = env._object_state()
    env.target_pose[:] = np.concatenate((position, quaternion))
    env._previous_orientation_error = 0.0
    for _ in range(49):
        _, _, terminated, truncated, info = env.step(env.reference_action)
        assert not terminated and not truncated
    _, _, terminated, truncated, info = env.step(env.reference_action)
    assert terminated and not truncated and info["is_success"]
    assert info["stable_duration_s"] == pytest.approx(1.0)


def test_drop_is_still_a_failure_with_goal_task():
    env = ReorientEnv()
    env.reset(seed=0)
    env.data.qpos[env.object_qpos : env.object_qpos + 3] = [0.4, 0, 0.04]
    _, _, terminated, truncated, info = env.step(env.reference_action)
    assert terminated and not truncated and info["failed"] and not info["is_success"]


def test_step_before_reset_rejected():
    env = ReorientEnv()
    with pytest.raises(RuntimeError, match="reset"):
        env.step(env.reference_action)


def test_goal_decoration_does_not_modify_physics():
    from griprecover.visualization import add_goal_box

    env = ReorientEnv()
    env.reset(seed=0)
    before = env.data.qpos.copy()
    geometry_count = env.model.ngeom
    scene = mujoco.MjvScene(env.model, maxgeom=10)
    add_goal_box(scene, env)
    assert scene.ngeom == 1
    assert env.model.ngeom == geometry_count
    np.testing.assert_array_equal(env.data.qpos, before)
