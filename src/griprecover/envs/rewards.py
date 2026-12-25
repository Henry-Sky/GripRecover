"""Distance-aware progress and settling rewards, without changing joint commands."""

import numpy as np


def reorient_reward_values(
    *,
    progress,
    error,
    action_change,
    angular_speed,
    stable,
    failed,
    success,
    dt,
    weights,
    adaptive=None,
    shaping=None,
    collision_excess_force=0.0,
    tilt_rad=0.0,
    tilt_speed_sq=0.0,
    grasp_valid=False,
    position_error=None,
    contact_fingers=None,
    clip=np.clip,
):
    far = 0.0
    progress_gain = weights["angular_progress"]
    action_gain = weights["action_change"]
    speed_reward = settling_penalty = 0.0
    if adaptive:
        near, distant = np.deg2rad([adaptive["near_deg"], adaptive["far_deg"]])
        if not 0 < near < distant or adaptive["target_speed_rad_s"] <= 0:
            raise ValueError("Invalid distance-aware reward configuration")
        fraction = clip((error - near) / (distant - near), 0, 1)
        far = fraction * fraction * (3 - 2 * fraction)
        progress_gain = (1 - far) * weights["angular_progress"] + far * adaptive[
            "far_progress_gain"
        ]
        action_gain = (1 - far) * adaptive["near_action_change"] + far * adaptive[
            "far_action_change"
        ]
        speed_reward = (
            adaptive["speed_gain"]
            * far
            * clip(progress / dt / adaptive["target_speed_rad_s"], -1, 1)
        )
        settling_penalty = adaptive["settle_speed_gain"] * (1 - far) * angular_speed**2
    terms = {
        "progress": progress_gain * progress,
        "error": -weights["orientation_error"] * error,
        "stable": weights["stable"] * stable,
        "action_change": -action_gain * action_change,
        "speed_toward_goal": speed_reward,
        "settling": -settling_penalty,
        "failure": -weights["failure"] * failed,
        "success": weights["success"] * success,
    }
    if shaping:
        level = (
            (error <= np.deg2rad(shaping["near_goal_deg"]))
            & (tilt_rad <= np.deg2rad(shaping["level_tolerance_deg"]))
            & (tilt_speed_sq <= shaping["level_speed_tolerance_rad_s"] ** 2)
            & (grasp_valid == 1)
            & (failed == 0)
        )
        if shaping["version"] == 3:
            level = level & (stable == 1)
        terms.update(
            interfinger_collision=-shaping["collision_penalty"]
            * clip(collision_excess_force / shaping["collision_force_scale_n"], 0, 1),
            tilt=-shaping["tilt_penalty"]
            * clip((tilt_rad / np.deg2rad(shaping["tilt_scale_deg"])) ** 2, 0, 1),
            tilt_speed=-shaping["tilt_speed_penalty"]
            * clip(tilt_speed_sq / shaping["tilt_speed_scale_rad_s"] ** 2, 0, 1),
            level_near_goal=shaping["level_bonus"] * level,
        )
        if shaping["version"] >= 2:
            if position_error is None or contact_fingers is None:
                raise ValueError("Contact/position reward requires measured inputs")
            support = shaping["contact_position"]
            required = support["required_fingers"]
            bonus_valid = failed == 0
            if shaping["version"] == 2:
                bonus_valid = bonus_valid & (
                    position_error <= support["contact_bonus_radius_m"]
                )
            distance = clip(position_error - support["position_deadband_m"], 0, None)
            terms.update(
                object_contact=support["contact_bonus"]
                * clip(contact_fingers, 0, required)
                / required
                * bonus_valid,
                contact_deficit=-support["contact_deficit_penalty"]
                * clip(required - contact_fingers, 0, required)
                / required,
                object_displacement=-support["position_penalty"]
                * clip(
                    (distance / support["position_scale_m"]) ** 2,
                    0,
                    support["position_cap"],
                ),
            )
    return sum(terms.values()), {"far_weight": far, **terms}


def reorient_reward(**kwargs):
    reward, terms = reorient_reward_values(**kwargs)
    return float(reward), terms
