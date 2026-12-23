"""Viewer-only target decorations; these never add physics geometries or forces."""

import mujoco
import numpy as np


def add_goal_box(scene: mujoco.MjvScene, env) -> None:
    if scene.ngeom >= scene.maxgeom:
        raise ValueError("No room for target geometry in the visual scene")
    rotation = env.data.xmat[env.palm_body].reshape(3, 3)
    position = env.data.xpos[env.palm_body] + rotation @ env.target_pose[:3]
    quaternion = np.zeros(4)
    mujoco.mju_mulQuat(quaternion, env.data.xquat[env.palm_body], env.target_pose[3:])
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, quaternion)
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_BOX,
        env.model.geom_size[env._object_geom],
        position,
        matrix,
        np.array([0.1, 0.9, 0.95, 0.22], dtype=np.float32),
    )
    scene.ngeom += 1
