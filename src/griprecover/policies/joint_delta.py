"""Stateful joint-target increments shared by CPU and GPU decoders."""

import numpy as np


def validate_delta_control(config):
    if config["mode"] != "joint_delta_v1":
        raise ValueError("Unsupported incremental control mode")
    for key in ("near_step_rad", "far_step_rad", "max_lead_rad"):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"Expected positive control bound: {key}")
    if not 0 < config["near_error_deg"] < config["far_error_deg"]:
        raise ValueError("Invalid control error transition")
    if config["near_step_rad"] > config["far_step_rad"]:
        raise ValueError("Near step must not exceed far step")


def delta_scale(error, config, *, clip=np.clip):
    near, far = np.deg2rad([config["near_error_deg"], config["far_error_deg"]])
    t = clip((error - near) / (far - near), 0, 1)
    t = t * t * (3 - 2 * t)
    return config["near_step_rad"] + t * (
        config["far_step_rad"] - config["near_step_rad"]
    )


def decode_delta(
    action, previous, measured, lower, upper, scale, config, *, clip=np.clip
):
    candidate = previous + clip(action, -1, 1) * scale
    # Rewrite the integrator target itself, preventing windup behind a blocked joint.
    candidate = clip(
        candidate, measured - config["max_lead_rad"], measured + config["max_lead_rad"]
    )
    return clip(candidate, lower, upper)
