"""Hold orientation metrics that respect primitive-object symmetries."""

import mujoco
import numpy as np


def orientation_metrics(quaternion, target, angular_velocity, metric: str):
    full_angle = float(2 * np.arccos(np.clip(abs(np.dot(quaternion, target)), 0, 1)))
    if metric == "full":
        return full_angle, float(np.linalg.norm(angular_velocity))
    if metric == "none":
        return 0.0, 0.0
    if metric != "axis":
        raise ValueError(f"Unknown orientation metric: {metric}")
    current_matrix, target_matrix = np.zeros(9), np.zeros(9)
    mujoco.mju_quat2Mat(current_matrix, quaternion)
    mujoco.mju_quat2Mat(target_matrix, target)
    axis = current_matrix.reshape(3, 3)[:, 2]
    target_axis = target_matrix.reshape(3, 3)[:, 2]
    angle = float(np.arccos(np.clip(abs(np.dot(axis, target_axis)), 0, 1)))
    tilt_velocity = angular_velocity - np.dot(angular_velocity, axis) * axis
    return angle, float(np.linalg.norm(tilt_velocity))
