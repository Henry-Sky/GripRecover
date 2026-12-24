"""Viewer-only target decorations; these never add physics geometries or forces."""

import mujoco
import numpy as np


def add_goal_outline(scene: mujoco.MjvScene, env) -> None:
    """Twelve cyan edges distinguish the goal from the one physical object."""
    if scene.ngeom + 12 > scene.maxgeom:
        raise ValueError("No room for target outline")
    rotation = env.data.xmat[env.palm_body].reshape(3, 3)
    center = env.data.xpos[env.palm_body] + rotation @ env.target_pose[:3]
    quaternion = np.zeros(4)
    mujoco.mju_mulQuat(quaternion, env.data.xquat[env.palm_body], env.target_pose[3:])
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, quaternion)
    corners = np.asarray([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    points = (
        center
        + (corners * env.model.geom_size[env._object_geom]) @ matrix.reshape(3, 3).T
    )
    for first in range(8):
        for second in range(first + 1, 8):
            if np.count_nonzero(corners[first] != corners[second]) != 1:
                continue
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom,
                mujoco.mjtGeom.mjGEOM_LINE,
                np.zeros(3),
                np.zeros(3),
                np.eye(3).ravel(),
                np.array([0.1, 0.9, 0.95, 1], dtype=np.float32),
            )
            mujoco.mjv_connector(
                geom, mujoco.mjtGeom.mjGEOM_LINE, 2.0, points[first], points[second]
            )
            scene.ngeom += 1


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
