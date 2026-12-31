"""Independent five-finger initial-grasp experiment; original task is unchanged."""

from pathlib import Path
import sys

if sys.platform == "linux":
    from mjlab.tasks.registry import register_mjlab_task
    from pod.tasks.cube_yaw.cfg import make_cube_yaw_env_cfg
    from common.config import load_config
    from common.embodiment import default_embodiment
    from pod.runners.ppo_cfg import cube_yaw_ppo_cfg
    from hands import entity_module

    _entity = entity_module(default_embodiment())

    INITIAL = Path(__file__).resolve().parents[2] / "configs" / "five_finger_initial.json"
    EXPERIMENT = "b2v4_yaw_five_finger_v1"

    def five_finger_env_cfg(play=False):
        cfg = make_cube_yaw_env_cfg(
            robot_cfg=_entity.robot_cfg(),
            cube_cfg=_entity.object_cfg(),
            grasp_cache_file=str(INITIAL),
            palm_body_name="palm",
            palm_center_geom_expr="palm_collision_.*",
            fingertip_geom_expr=".*_contact_.*",
            minimum_height=0.14,
            nconmax=128,
            njmax=1024,
            effort_limit=0.5,
            direction=-1,
            play=play,
            domain_randomization=not play,
        )
        # Preserve the previewed grasp: do not rotate, scale or displace the cube
        # independently of its single full-hand initial state.
        cfg.events["reset_from_grasp_cache"].params.update(
            scale_list=(1.0,),
            scale_jitter=0.0,
            pose_range={},
        )
        return cfg

    def five_finger_ppo_cfg():
        exp = load_config("train")["experiments"]["five_finger"]
        cfg = cube_yaw_ppo_cfg()
        cfg.experiment_name = exp["experiment_name"]
        cfg.run_name = exp["run_name"]
        cfg.resume = exp["resume"]
        cfg.seed = exp["seed"]
        cfg.save_interval = exp["save_interval"]
        return cfg

    register_mjlab_task(
        task_id="Mjlab-B2v4-Cube-Yaw-FiveFinger",
        env_cfg=five_finger_env_cfg(),
        play_env_cfg=five_finger_env_cfg(play=True),
        rl_cfg=five_finger_ppo_cfg(),
    )
