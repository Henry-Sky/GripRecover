# SPDX-License-Identifier: Apache-2.0
# Adapted from in-hand-rotation-mjlab, commit 0ab03eb2244b4a1a020d94ef38a4823bb9e15ba0.
# See NOTICE for source paths and modifications.
"""Physical randomization wired from configs/randomization.json; no LEAP servo constants."""

from common.config import load_config
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from pod.tasks.cube_yaw import mdp as hand_cube_mdp


def apply_yaw_randomization(cfg, *, effort_limit: float) -> None:
    rnd = load_config("randomization")
    com = rnd["cube_com_offset_m"]
    cfg.events["dr_cube_com"] = EventTermCfg(
        func=hand_cube_mdp.randomize_body_ipos,
        mode="reset",
        params={
            "ranges": {i: (-com, com) for i in range(3)},
            "distribution": "uniform",
            "operation": "add",
            "asset_cfg": SceneEntityCfg("cube", body_names=("cube",)),
        },
    )
    cfg.events["dr_shared_contact_friction"] = EventTermCfg(
        func=hand_cube_mdp.randomize_shared_contact_friction,
        mode="reset",
        params={
            "friction_range": tuple(rnd["shared_contact_friction"]),
            "hand_cfg": SceneEntityCfg("robot", geom_names=(".*",)),
            "cube_cfg": SceneEntityCfg("cube", geom_names=("cube_geom",)),
            "axes": (0,),
        },
    )
    cfg.events["dr_cube_mass"] = EventTermCfg(
        func=hand_cube_mdp.randomize_body_mass,
        mode="reset",
        params={
            "mass_range": tuple(rnd["cube_mass_scale"]),
            "distribution": "uniform",
            "operation": "scale",
            "asset_cfg": SceneEntityCfg("cube", body_names=("cube",)),
        },
    )
    cfg.events["dr_robot_link_masses"] = EventTermCfg(
        func=hand_cube_mdp.randomize_body_mass,
        mode="reset",
        params={
            "mass_range": tuple(rnd["robot_link_mass_scale"]),
            "distribution": "uniform",
            "operation": "scale",
            "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
        },
    )
    cfg.events["dr_motor_friction"] = EventTermCfg(
        func=hand_cube_mdp.randomize_dof_frictionloss,
        mode="reset",
        params={
            "ranges": tuple(rnd["motor_friction_scale"]),
            "distribution": "uniform",
            "operation": "scale",
            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        },
    )
    cfg.events["dr_motor_damping"] = EventTermCfg(
        func=hand_cube_mdp.randomize_dof_damping,
        mode="reset",
        params={
            "ranges": tuple(rnd["motor_damping_scale"]),
            "distribution": "uniform",
            "operation": "scale",
            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        },
    )
    cfg.events["dr_robot_pd_gains"] = EventTermCfg(
        func=hand_cube_mdp.randomize_pd_gains,
        mode="startup",
        params={
            "kp_range": tuple(rnd["pd_gain_scale"]),
            "kd_range": tuple(rnd["pd_gain_scale"]),
            "distribution": "uniform",
            "operation": "scale",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    cfg.events["dr_action_delay"] = EventTermCfg(
        func=hand_cube_mdp.sync_actuator_delays,
        mode="reset",
        params={
            "lag_range": tuple(
                int(round(multiplier * cfg.decimation))
                for multiplier in rnd["action_delay_control_periods"]
            ),
            "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
        },
    )
    cfg.events["dr_effort_limits"] = EventTermCfg(
        func=hand_cube_mdp.set_actuator_effort_limits,
        mode="reset",
        params={
            "effort_limit": tuple(
                scale * effort_limit for scale in rnd["effort_limit_scale"]
            ),
            "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
        },
    )
