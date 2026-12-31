# SPDX-License-Identifier: Apache-2.0
# Adapted from in-hand-rotation-mjlab, commit 0ab03eb2244b4a1a020d94ef38a4823bb9e15ba0.
# See NOTICE for source paths and modifications.
"""Continuous cube-yaw configuration, independent of the hand embodiment."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig
from pod.tasks.cube_yaw import mdp as hand_cube_mdp
from pod.mdp.actions import JointPositionDeltaActionCfg
from pathlib import Path
from mjlab.entity import EntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from pod.tasks.cube_yaw.randomization import apply_yaw_randomization

_ACTOR_OBS_DELAY_MIN_LAG = 0
_ACTOR_OBS_DELAY_MAX_LAG = 1
_ACTOR_OBS_DELAY_HOLD_PROB = 0.9
_ACTOR_OBS_DELAY_UPDATE_PERIOD = 10


def make_cube_yaw_env_cfg(
    *,
    robot_cfg: EntityCfg,
    cube_cfg: EntityCfg,
    grasp_cache_file: str,
    palm_body_name: str,
    palm_center_geom_expr: str,
    fingertip_geom_expr: str,
    minimum_height: float,
    nconmax: int,
    njmax: int,
    effort_limit: float,
    direction: int = -1,
    play: bool = False,
    domain_randomization: bool = True,
) -> ManagerBasedRlEnvCfg:
    """Bind the copied yaw recipe to validated robot/cube entities and a cache.

    This function does not create a hand model or certify cache validity. The
    embodiment and full-state cache reset contract are validated in P1.
    """
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")
    if not Path(grasp_cache_file).is_file():
        raise FileNotFoundError(f"Grasp cache is required: {grasp_cache_file}")
    if min(nconmax, njmax) <= 0 or effort_limit <= 0:
        raise ValueError("Contact capacities and effort_limit must be positive")
    actor_terms = {
        "joint_pos": ObservationTermCfg(
            func=envs_mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.01, n_max=0.01),
            delay_min_lag=_ACTOR_OBS_DELAY_MIN_LAG,
            delay_max_lag=_ACTOR_OBS_DELAY_MAX_LAG,
            delay_hold_prob=_ACTOR_OBS_DELAY_HOLD_PROB,
            delay_update_period=_ACTOR_OBS_DELAY_UPDATE_PERIOD,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                # Include encoder offset effects in the measured proprioception stream.
                "biased": True,
            },
        ),
        "prev_commanded_joint_pos": ObservationTermCfg(
            func=hand_cube_mdp.joint_pos_commanded,
            params={
                "action_name": "joint_pos",
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
    }

    critic_terms = {
        "joint_pos": ObservationTermCfg(
            func=envs_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
        "joint_vel": ObservationTermCfg(
            func=envs_mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
        "joint_pos_error": ObservationTermCfg(
            func=hand_cube_mdp.joint_pos_command_error,
            params={
                "action_name": "joint_pos",
                "biased": True,
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
        "prev_commanded_joint_pos": ObservationTermCfg(
            func=hand_cube_mdp.joint_pos_commanded,
            params={
                "action_name": "joint_pos",
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
        "cube_pose_palm": ObservationTermCfg(
            func=hand_cube_mdp.cube_pose_in_palm_frame,
            params={
                "object_name": "cube",
                "hand_cfg": SceneEntityCfg("robot", body_names=("palm",)),
                "palm_center_geom_expr": "palm_collision_.*",
            },
        ),
        "cube_lin_vel_palm": ObservationTermCfg(
            func=hand_cube_mdp.cube_lin_vel_in_palm_frame,
            params={
                "object_name": "cube",
                "hand_cfg": SceneEntityCfg("robot", body_names=("palm",)),
                "palm_center_geom_expr": "palm_collision_.*",
            },
        ),
        "cube_ang_vel_palm": ObservationTermCfg(
            func=hand_cube_mdp.cube_ang_vel_in_palm_frame,
            params={
                "object_name": "cube",
                "hand_cfg": SceneEntityCfg("robot", body_names=("palm",)),
                "palm_center_geom_expr": "palm_collision_.*",
            },
        ),
        "cube_size": ObservationTermCfg(
            func=hand_cube_mdp.cube_size,
            params={"object_name": "cube", "geom_name": "cube_geom"},
        ),
        "cube_mass": ObservationTermCfg(
            func=hand_cube_mdp.cube_mass,
            params={"object_name": "cube", "body_name": "cube"},
        ),
        "cube_com_offset_b": ObservationTermCfg(
            func=hand_cube_mdp.cube_com_offset_b,
            params={"object_name": "cube", "body_name": "cube"},
        ),
        "cube_friction": ObservationTermCfg(
            func=hand_cube_mdp.cube_friction_coeff,
            params={"object_name": "cube", "geom_name": "cube_geom", "axis": 0},
        ),
    }

    observations = {
        "actor": ObservationGroupCfg(
            actor_terms,
            enable_corruption=True,
            history_length=10,
            flatten_history_dim=True,
        ),
        "critic": ObservationGroupCfg(
            critic_terms,
            enable_corruption=False,
            history_length=1,
            flatten_history_dim=True,
        ),
    }

    actions: dict[str, ActionTermCfg] = {
        "joint_pos": JointPositionDeltaActionCfg(
            entity_name="robot",
            actuator_names=(".*",),
            scale=1.0,
            offset=0.0,
            use_default_offset=False,
            clip_to_joint_limits=True,
            use_soft_joint_pos_limits=True,
            delta_min=-(1 / 24),
            delta_max=(1 / 24),
            interpolate_decimation=True,
        )
    }

    commands: dict[str, CommandTermCfg] = {
        "frame_viz": hand_cube_mdp.HandCubeFrameVizCommandCfg(
            hand_name="robot",
            object_name="cube",
            palm_body_name="palm",
            palm_center_geom_expr="palm_collision_.*",
            resampling_time_range=(1e9, 1e9),
            debug_vis=True,
        ),
    }

    events = {
        # Required for fixed-base mocap robots in vectorized envs:
        # place each hand at its own env origin on every reset.
        "reset_base": EventTermCfg(
            func=envs_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        "reset_robot_joints": EventTermCfg(
            func=envs_mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.03, 0.03),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
        "reset_cube_pose": EventTermCfg(
            func=envs_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("cube"),
                "pose_range": {
                    "x": (-0.015, 0.015),
                    "y": (-0.015, 0.015),
                    "z": (-0.01, 0.01),
                    "yaw": (-3.14, 3.14),
                },
                "velocity_range": {},
            },
        ),
    }

    rewards = {
        # LEAPSim-inspired reward with an additional drift-gated rotation term:
        # R_rotate = clip(ω_fd_z) * drift_factor(xyz, roll/pitch error from reset)
        "rotate_finite_diff": RewardTermCfg(
            func=hand_cube_mdp.object_yaw_finite_diff_clipped,
            weight=1.25,
            params={
                "object_name": "cube",
                "clip_min": -0.25,
                "clip_max": 0.25,
                # Smooth finite-difference yaw over recent steps for robustness.
                "history_steps": 4,
                # Multiplicative drift gate on non-yaw motion from reset pose.
                # If position drift > 2 cm or roll/pitch tilt drift > threshold,
                # reduce this reward to 10% (step mode).
                "drift_position_threshold": 0.02,
                "drift_tilt_threshold": 0.35,
                "drift_mode": "step",
                "drift_inside_factor": 1.0,
                "drift_outside_factor": 0.1,
            },
        ),
        # "fingertip_contact": RewardTermCfg(
        #   func=hand_cube_mdp.fingertip_cube_contact_fraction,
        #   weight=0.1,
        #   params={"sensor_name": "fingertip_cube_contact"},
        # ),
        "object_linvel_penalty": RewardTermCfg(
            func=hand_cube_mdp.object_linvel_l1,
            weight=-0.3,
            params={"object_name": "cube"},
        ),
        "pose_diff_penalty": RewardTermCfg(
            func=hand_cube_mdp.pose_diff_l2_from_reset,
            weight=-0.1,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                "average_per_joint": False,
                "joint_tolerance": 0.4,
            },
        ),
        "torque_penalty": RewardTermCfg(
            func=hand_cube_mdp.joint_torque_l2,
            weight=-0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
        "work_penalty": RewardTermCfg(
            func=hand_cube_mdp.actuator_work_l2_penalty,
            weight=-0.05,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
        "object_fallen": RewardTermCfg(
            func=hand_cube_mdp.object_fallen,
            weight=-10.0,
            params={"object_name": "cube", "minimum_height": 0.2},
        ),
    }

    terminations = {
        "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
        "cube_fell": TerminationTermCfg(
            func=envs_mdp.root_height_below_minimum,
            params={"minimum_height": 0.2, "asset_cfg": SceneEntityCfg("cube")},
        ),
        "cube_too_fast": TerminationTermCfg(
            func=hand_cube_mdp.object_linear_speed_above,
            params={"max_linear_speed": 1.0, "asset_cfg": SceneEntityCfg("cube")},
        ),
        "cube_pose_deviation": TerminationTermCfg(
            func=hand_cube_mdp.object_pose_rp_position_deviation_from_reset,
            params={
                "max_position_error": 0.08,
                "max_tilt_error": 0.8,
                "asset_cfg": SceneEntityCfg("cube"),
            },
        ),
        "nan": TerminationTermCfg(func=envs_mdp.nan_detection),
    }

    metrics = {
        "rotation_progress": MetricsTermCfg(
            func=hand_cube_mdp.object_rotation_progress,
            params={
                "asset_cfg": SceneEntityCfg("cube"),
                "target_yaw_rate": 0.20,
                "position_threshold": 0.02,
                "tilt_threshold": 0.35,
            },
        ),
        "linear_speed": MetricsTermCfg(
            func=hand_cube_mdp.object_linear_speed,
            params={"asset_cfg": SceneEntityCfg("cube")},
        ),
        "position_error": MetricsTermCfg(
            func=hand_cube_mdp.object_pose_rp_error_from_reset,
            params={
                "component": "position",
                "asset_cfg": SceneEntityCfg("cube"),
            },
        ),
        "tilt_error": MetricsTermCfg(
            func=hand_cube_mdp.object_pose_rp_error_from_reset,
            params={
                "component": "tilt",
                "asset_cfg": SceneEntityCfg("cube"),
            },
        ),
    }

    # Smooth progress-based curriculum from episode metric `rotation_progress`.
    # As progress improves, penalties are increased toward their final strengths.
    curriculum = {
        "object_linvel_penalty_weight": CurriculumTermCfg(
            func=hand_cube_mdp.reward_weight_by_metric_progress,
            params={
                "reward_name": "object_linvel_penalty",
                "metric_name": "rotation_progress",
                "progress_min": 0.05,
                "progress_max": 0.25,
                "weight_min": -0.03,
                "weight_max": -0.3,
                "ema_alpha": 0.08,
                "weight_lerp": 0.15,
            },
        ),
        "pose_diff_penalty_weight": CurriculumTermCfg(
            func=hand_cube_mdp.reward_weight_by_metric_progress,
            params={
                "reward_name": "pose_diff_penalty",
                "metric_name": "rotation_progress",
                "progress_min": 0.05,
                "progress_max": 0.25,
                "weight_min": -0.01,
                "weight_max": -0.1,
                "ema_alpha": 0.08,
                "weight_lerp": 0.15,
            },
        ),
        "torque_penalty_weight": CurriculumTermCfg(
            func=hand_cube_mdp.reward_weight_by_metric_progress,
            params={
                "reward_name": "torque_penalty",
                "metric_name": "rotation_progress",
                "progress_min": 0.05,
                "progress_max": 0.25,
                "weight_min": -0.1,
                "weight_max": -1.0,
                "ema_alpha": 0.08,
                "weight_lerp": 0.15,
            },
        ),
        "work_penalty_weight": CurriculumTermCfg(
            func=hand_cube_mdp.reward_weight_by_metric_progress,
            params={
                "reward_name": "work_penalty",
                "metric_name": "rotation_progress",
                "progress_min": 0.05,
                "progress_max": 0.25,
                "weight_min": -0.01,
                "weight_max": -0.1,
                "ema_alpha": 0.08,
                "weight_lerp": 0.15,
            },
        ),
    }

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(),
            entities={},
            num_envs=1,
            env_spacing=0.6,
        ),
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        metrics=metrics,
        curriculum=curriculum,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="palm",
            distance=0.45,
            elevation=-25,
            azimuth=110,
        ),
        sim=SimulationCfg(
            nconmax=nconmax,
            njmax=njmax,
            mujoco=MujocoCfg(
                timestep=0.005,
                iterations=10,
                ls_iterations=20,
                impratio=10,
                cone="elliptic",
            ),
        ),
        decimation=10,
        # Match LEAP: 400 control steps at 20 Hz.
        episode_length_s=20.0,
        scale_rewards_by_dt=True,
    )
    cfg.scene.entities = {"robot": robot_cfg, "cube": cube_cfg}
    for group in cfg.observations.values():
        for term in group.terms.values():
            if "hand_cfg" in term.params:
                term.params["hand_cfg"] = SceneEntityCfg("robot", body_names=(palm_body_name,))
            if "palm_center_geom_expr" in term.params:
                term.params["palm_center_geom_expr"] = palm_center_geom_expr
    cfg.commands["frame_viz"].palm_body_name = palm_body_name
    cfg.commands["frame_viz"].palm_center_geom_expr = palm_center_geom_expr
    cfg.viewer.body_name = palm_body_name
    cfg.rewards["rotate_finite_diff"].params["negate_yaw_rate"] = direction == -1
    cfg.rewards["object_fallen"].params["minimum_height"] = minimum_height
    cfg.terminations["cube_fell"].params["minimum_height"] = minimum_height
    cfg.metrics["rotation_progress"].params["direction"] = direction
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="fingertip_cube_contact",
            primary=ContactMatch(mode="geom", pattern=fingertip_geom_expr, entity="robot"),
            secondary=ContactMatch(mode="geom", pattern="cube_geom", entity="cube"),
            fields=("found",),
            reduce="none",
            num_slots=1,
        ),
    )
    cfg.sim.contact_sensor_maxmatch = 256
    cfg.metrics["fingertip_contact_count"] = MetricsTermCfg(
        func=hand_cube_mdp.contact_count, params={"sensor_name": "fingertip_cube_contact"}
    )
    cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
    cfg.events["reset_robot_joints"].params["velocity_range"] = (0.0, 0.0)
    cfg.events["reset_from_grasp_cache"] = EventTermCfg(
        func=hand_cube_mdp.reset_from_grasp_cache,
        mode="reset",
        params={
            "cache_file": str(Path(grasp_cache_file).resolve()),
            "scale_list": (1.0,) if play else (0.95, 0.9, 1.0, 1.05, 1.1),
            "scale_jitter": 0.0 if play else 0.025,
            "cube_cfg": SceneEntityCfg("cube", geom_names=("cube_geom",)),
            "robot_cfg": SceneEntityCfg("robot", body_names=(palm_body_name,)),
            "palm_body_name": palm_body_name,
            "action_name": "joint_pos",
            "pose_range": {
                "x": (-0.003, 0.003),
                "y": (-0.003, 0.003),
                "z": (-0.002, 0.002),
                "yaw": (-3.14, 3.14),
            },
        },
    )
    if domain_randomization:
        apply_yaw_randomization(cfg, effort_limit=effort_limit)
    if play:
        cfg.episode_length_s = 1e9
        cfg.observations["actor"].enable_corruption = False
        cfg.curriculum = {}
    return cfg
