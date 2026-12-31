# SPDX-License-Identifier: Apache-2.0
# Adapted from in-hand-rotation-mjlab, commit 0ab03eb2244b4a1a020d94ef38a4823bb9e15ba0.
# See NOTICE for source paths and modifications.
"""Physical randomization from the yaw recipe; no LEAP servo constants."""

from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from pod.tasks.cube_yaw import mdp as hand_cube_mdp


def apply_yaw_randomization(cfg, *, effort_limit: float) -> None:
    cfg.events["dr_cube_com"] = EventTermCfg(
        func=hand_cube_mdp.randomize_body_ipos,
        mode="reset",
        params={
            "ranges": {0: (-0.002, 0.002), 1: (-0.002, 0.002), 2: (-0.002, 0.002)},
            "distribution": "uniform",
            "operation": "add",
            "asset_cfg": SceneEntityCfg("cube", body_names=("cube",)),
        },
    )

    cfg.events["dr_shared_contact_friction"] = EventTermCfg(
        func=hand_cube_mdp.randomize_shared_contact_friction,
        mode="reset",
        params={
            "friction_range": (0.6, 1.4),
            "hand_cfg": SceneEntityCfg("robot", geom_names=(".*",)),
            "cube_cfg": SceneEntityCfg("cube", geom_names=("cube_geom",)),
            "axes": (0,),
        },
    )

    cfg.events["dr_cube_mass"] = EventTermCfg(
        func=hand_cube_mdp.randomize_body_mass,
        mode="reset",
        params={
            "mass_range": (0.7, 1.4),
            "distribution": "uniform",
            "operation": "scale",
            "asset_cfg": SceneEntityCfg("cube", body_names=("cube",)),
        },
    )

    cfg.events["dr_robot_link_masses"] = EventTermCfg(
        func=hand_cube_mdp.randomize_body_mass,
        mode="reset",
        params={
            "mass_range": (0.8, 1.2),
            "distribution": "uniform",
            "operation": "scale",
            "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
        },
    )

    cfg.events["dr_motor_friction"] = EventTermCfg(
        func=hand_cube_mdp.randomize_dof_frictionloss,
        mode="reset",
        params={
            "ranges": (0.5, 1.8),
            "distribution": "uniform",
            "operation": "scale",
            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        },
    )

    cfg.events["dr_motor_damping"] = EventTermCfg(
        func=hand_cube_mdp.randomize_dof_damping,
        mode="reset",
        params={
            "ranges": (0.6, 1.6),
            "distribution": "uniform",
            "operation": "scale",
            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        },
    )

    cfg.events["dr_robot_pd_gains"] = EventTermCfg(
        func=hand_cube_mdp.randomize_pd_gains,
        mode="startup",
        params={
            "kp_range": (0.9, 1.1),
            "kd_range": (0.9, 1.1),
            "distribution": "uniform",
            "operation": "scale",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    cfg.events["dr_action_delay"] = EventTermCfg(
        func=hand_cube_mdp.sync_actuator_delays,
        mode="reset",
        params={
            "lag_range": (
                int(round(0.5 * cfg.decimation)),
                int(round(1.5 * cfg.decimation)),
            ),
            "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
        },
    )

    cfg.events["dr_effort_limits"] = EventTermCfg(
        func=hand_cube_mdp.set_actuator_effort_limits,
        mode="reset",
        params={
            "effort_limit": (
                0.9 * effort_limit,
                1.1 * effort_limit,
            ),
            "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
        },
    )
