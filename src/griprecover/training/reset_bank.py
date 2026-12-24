"""Explicit offline reset restoration; never called by canonical CPU evaluation."""

import mujoco
import numpy as np


def restore_bank_row(env, arrays, index):
    mujoco.mj_resetData(env.model, env.data)
    for name in ("qpos", "qvel", "qacc_warmstart", "ctrl"):
        getattr(env.data, name)[:] = arrays[name][index]
    env.data.time = 0
    env.target_pose[:] = arrays["target"][index]
    env.elapsed_steps = env.stable_steps = 0
    env._done = False
    env._has_reset = True
    env._last_action = env.hand.targets_to_action(
        env.data.ctrl[env.hand.actuator_ids]
    ).astype(np.float32)
    mujoco.mj_forward(env.model, env.data)
    observation, info = env._observe()
    env._previous_orientation_error = info["orientation_error_rad"]
    return observation, info


def cube_symmetry_near_start(env):
    """Re-label equal-sided cube body axes only at reset, preserving initial geometry.

    This is a synthetic start, not an expert trajectory from the canonical start.
    The frozen goal is never changed. Subsequent settling uses real physics only.
    """
    size = env.model.geom_size[env._object_geom]
    if not np.allclose(size, size[0], rtol=0, atol=1e-12):
        raise ValueError("Symmetry initialization requires an equal-sided cube")
    original = env.data.qpos[env.object_qpos + 3 : env.object_qpos + 7].copy()
    best_error, best = float("inf"), None
    for axis in np.eye(3):
        for angle in (-np.pi / 2, np.pi / 2):
            delta, q = np.zeros(4), np.zeros(4)
            mujoco.mju_axisAngle2Quat(delta, axis, angle)
            mujoco.mju_mulQuat(q, original, delta)
            env.data.qpos[env.object_qpos + 3 : env.object_qpos + 7] = q
            mujoco.mj_forward(env.model, env.data)
            _, info = env._observe()
            if info["orientation_error_rad"] < best_error:
                best_error, best = info["orientation_error_rad"], q.copy()
    env.data.qpos[env.object_qpos + 3 : env.object_qpos + 7] = best
    env.data.qacc_warmstart[:] = 0
    mujoco.mj_forward(env.model, env.data)
    return best_error
