"""Backend-independent tilt geometry and bounded shaping configuration."""

import numpy as np

REWARD_FIELDS = ("reward", "adaptive_reward", "reward_shaping")


def task_without_rewards(task):
    return {k: v for k, v in task.items() if k not in REWARD_FIELDS}


def validate_shaping(config):
    if config is None:
        return
    if config["version"] not in (1, 2, 3):
        raise ValueError("Unsupported Reorient shaping version")
    if config.get("precision"):
        precision = config["precision"]
        scales, weights = precision["scales_deg"], precision["weights"]
        inner, outer = precision["settle_range_deg"]
        if (
            len(scales) != len(weights)
            or not scales
            or not np.isfinite(scales).all()
            or min(scales) <= 0
            or not np.isfinite(weights).all()
            or min(weights) < 0
            or not 0 < inner < outer
            or not np.isfinite(
                [inner, outer, precision["angular_deadband_rad_s"]]
            ).all()
            or precision["angular_deadband_rad_s"] < 0
        ):
            raise ValueError("Invalid precision shaping configuration")
    for key in (
        "collision_force_scale_n",
        "tilt_scale_deg",
        "tilt_speed_scale_rad_s",
        "near_goal_deg",
        "level_tolerance_deg",
        "level_speed_tolerance_rad_s",
    ):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"Expected positive shaping parameter: {key}")
    for key in (
        "collision_force_deadband_n",
        "collision_penalty",
        "tilt_penalty",
        "tilt_speed_penalty",
        "level_bonus",
    ):
        if not np.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"Expected nonnegative shaping parameter: {key}")
    if config["version"] >= 2:
        support = config["contact_position"]
        if support["required_fingers"] != 2:
            raise ValueError("Contact shaping must preserve the two-finger criterion")
        for key in ("contact_bonus_radius_m", "position_scale_m", "position_cap"):
            if not np.isfinite(support[key]) or support[key] <= 0:
                raise ValueError(f"Expected positive contact/position parameter: {key}")
        for key in (
            "contact_bonus",
            "contact_deficit_penalty",
            "position_penalty",
            "position_deadband_m",
        ):
            if not np.isfinite(support[key]) or support[key] < 0:
                raise ValueError(
                    f"Expected nonnegative contact/position parameter: {key}"
                )
        if config["version"] == 3 and (
            support.get("contact_bonus_gate") != "recoverable"
            or config.get("level_bonus_gate") != "joint_stability"
        ):
            raise ValueError(
                "Shaping v3 requires recoverable contact and joint-stability gates"
            )


def rotate_components(q, vector, *, inverse=False):
    """Rotate a vector using wxyz arrays/tensors without backend-specific imports."""
    w = q[..., 0]
    sign = -1 if inverse else 1
    x, y, z = (sign * q[..., i] for i in (1, 2, 3))
    vx, vy, vz = vector
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    )


def tilt_cosine(quaternion, target_quaternion, up):
    """Goal-relative up alignment; pure rotation about world up has zero tilt."""
    body_up = rotate_components(target_quaternion, up, inverse=True)
    current_up = rotate_components(quaternion, body_up)
    return sum(current_up[i] * up[i] for i in range(3))


def tilt_speed_squared(angular_velocity, up):
    vertical = sum(angular_velocity[..., i] * up[i] for i in range(3))
    return sum(angular_velocity[..., i] ** 2 for i in range(3)) - vertical**2


def relative_rotation6d(current, target):
    """First two columns of R_target R_current^T, invariant to quaternion signs."""
    cw, cx, cy, cz = (current[..., i] for i in range(4))
    tw, tx, ty, tz = (target[..., i] for i in range(4))
    w = tw * cw + tx * cx + ty * cy + tz * cz
    x = -tw * cx + tx * cw - ty * cz + tz * cy
    y = -tw * cy + tx * cz + ty * cw - tz * cx
    z = -tw * cz - tx * cy + ty * cx + tz * cw
    return (
        1 - 2 * (y * y + z * z),
        2 * (x * y + w * z),
        2 * (x * z - w * y),
        2 * (x * y - w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z + w * x),
    )
