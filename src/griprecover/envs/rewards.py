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
    return sum(terms.values()), {"far_weight": far, **terms}


def reorient_reward(**kwargs):
    reward, terms = reorient_reward_values(**kwargs)
    return float(reward), terms
