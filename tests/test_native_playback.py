"""Native replay controls restore state and preserve the configured control period."""

import numpy as np
import pytest

from hands.b2v4.spec import FINGERS, build_spec, compile_scene
from mac.native_playback import NativePlayback


def make_replay(**kwargs):
    model, data = compile_scene(build_spec())
    cache = {
        "joint_pos": np.zeros((1, 20)),
        "joint_vel": np.zeros((1, 20)),
        "cmd_targets": np.full((1, 20), 0.1),
        "cube_pose_rel": np.array([[0.0, 0.0, 0.043, 1.0, 0.0, 0.0, 0.0]]),
        "cube_lin_vel": np.zeros((1, 3)),
        "cube_ang_vel": np.zeros((1, 3)),
    }
    return NativePlayback(model, data, cache, lambda obs: np.zeros(20), fingers=FINGERS, **kwargs)


def test_control_period_uses_actual_physics_timestep():
    replay = make_replay()
    replay.step()
    assert replay.data.time == pytest.approx(0.05)
    assert replay.substeps * replay.model.opt.timestep == pytest.approx(0.05)


def test_reset_restores_pose_commands_history_and_clears_external_force():
    replay = make_replay()
    initial_qpos = replay.data.qpos.copy()
    for _ in range(3):
        replay.step()
    replay.data.xfrc_applied[:] = 1.0
    replay.joint_history[:] = 42.0
    replay.command_history[:] = -42.0
    replay.reset()
    np.testing.assert_allclose(replay.data.qpos, initial_qpos)
    np.testing.assert_allclose(replay.data.ctrl[replay.actuators], 0.1)
    np.testing.assert_allclose(replay.joint_history, 0.0)
    np.testing.assert_allclose(replay.command_history, 0.1)
    assert not replay.data.xfrc_applied.any()
    assert replay.data.time == 0.0
    assert replay.steps == 0


def test_drop_is_reported_and_reset_recovers():
    replay = make_replay()
    replay.data.qpos[replay.cube_qadr + 2] = 0.05
    assert replay.failure_reason() == "物块掉落"
    replay.reset()
    assert replay.failure_reason() is None


def test_manual_control_advances_physics_without_calling_policy():
    replay = make_replay()

    def forbidden_actor(obs):
        raise AssertionError("Policy must not run during manual control")

    replay.actor = forbidden_actor
    replay.data.ctrl[replay.actuators] = 0.3
    replay.step(policy_enabled=False)
    np.testing.assert_allclose(replay.target, 0.3)
    np.testing.assert_allclose(replay.data.ctrl[replay.actuators], 0.3)
    assert replay.data.time == pytest.approx(0.05)
    assert np.any(replay.data.qpos[replay.qadr] != 0)


def test_policy_resumes_from_manual_target_instead_of_old_command():
    replay = make_replay()
    replay.data.ctrl[replay.actuators] = 0.3
    replay.adopt_manual_target()
    replay.step()
    np.testing.assert_allclose(replay.target, 0.3)
    np.testing.assert_allclose(replay.command_history[-1], 0.3)


def test_capture_state_roundtrips_through_playback():
    """capture_state 保存的状态经 NativePlayback 恢复后必须还原同一世界状态。"""
    import mujoco

    from mac.native_playback import capture_state

    model, data = compile_scene(build_spec())
    mujoco.mj_forward(model, data)
    state = capture_state(model, data, FINGERS)
    assert state["joint_pos"].shape == (1, 20)
    assert state["cmd_targets"].shape == (1, 20)
    assert state["cube_pose_rel"].shape == (1, 7)
    world_pos = data.qpos[-7:-4].copy()
    world_quat = data.qpos[-4:].copy()
    cache = dict(state)
    replay = NativePlayback(model, data, cache, lambda obs: np.zeros(20), fingers=FINGERS)
    np.testing.assert_allclose(replay.data.qpos[replay.cube_qadr : replay.cube_qadr + 3], world_pos, atol=1e-9)
    restored_quat = replay.data.qpos[replay.cube_qadr + 3 : replay.cube_qadr + 7]
    dot = abs(float(np.dot(world_quat, restored_quat)))
    assert dot == pytest.approx(1.0, abs=1e-9)
