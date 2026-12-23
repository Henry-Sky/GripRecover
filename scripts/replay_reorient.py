"""Replay a single known-reachable goal from a fresh reset and record all actions."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from griprecover.envs.orientation import orientation_metrics
from griprecover.envs.reorient import ReorientEnv
from griprecover.evaluation.hold import run_metadata
from griprecover.policies.reorient_replay import DEFAULT_REPLAY, ReorientReplay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", type=Path, default=DEFAULT_REPLAY)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/reorient_replay.json")
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.controller.read_text())
    metadata = run_metadata()
    env = ReorientEnv(variation=cfg["variation"])
    try:
        obs, reset_info = env.reset(seed=cfg["seed"])
        controller = ReorientReplay(env, seed=cfg["seed"], config_path=args.controller)
        goal = env.target_pose.copy()
        initial_quaternion = env.initial_pose[3:].copy()
        report = {
            "schema_version": 1,
            "complete": False,
            "scope": "one development trajectory; not a learned or general policy",
            "metadata": metadata,
            "task_config": env.config,
            "controller_config": cfg,
            "joint_names": list(env.hand.joint_names),
            "joint_limits_rad": np.column_stack(
                (env.hand.lower, env.hand.upper)
            ).tolist(),
            "control_timestep_s": env.hand.control_timestep,
            "initial_observation": {key: value.tolist() for key, value in obs.items()},
            "initial_orientation_error_rad": reset_info["orientation_error_rad"],
            "trace": [],
        }
        while True:
            action = controller.action(env.elapsed_steps)
            obs, reward, terminated, truncated, info = env.step(action)
            if not np.array_equal(env.target_pose, goal):
                raise AssertionError("Replay changed the goal")
            if np.any(env.data.xfrc_applied) or np.any(env.data.qfrc_applied):
                raise AssertionError("Unexpected external force in replay")
            report["trace"].append(
                {
                    "elapsed_s": info["elapsed_s"],
                    "observation": {key: value.tolist() for key, value in obs.items()},
                    "requested_action": action.tolist(),
                    "executed_action": info["executed_action"].tolist(),
                    "executed_joint_targets_rad": env.data.ctrl[
                        env.hand.actuator_ids
                    ].tolist(),
                    "reward": reward,
                    "orientation_error_rad": info["orientation_error_rad"],
                    "stable_duration_s": info["stable_duration_s"],
                    "is_stable": info["is_stable"],
                }
            )
            if terminated or truncated:
                break
        rotation, _ = orientation_metrics(
            env._object_state()[1], initial_quaternion, np.zeros(3), "full"
        )
        report["summary"] = {
            key: info[key]
            for key in (
                "is_success",
                "failed",
                "failure_reason",
                "elapsed_s",
                "orientation_error_rad",
                "position_error_m",
                "stable_duration_s",
                "contact_fingers",
                "target_angle_rad",
            )
        }
        report["summary"].update(
            terminated=terminated,
            truncated=truncated,
            actual_object_rotation_rad=rotation,
            mujoco_warning_counts=env.data.warning.number.tolist(),
            goal_unchanged=True,
            no_external_forces=True,
        )
        report["complete"] = True
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["summary"], indent=2))
        print(args.output.resolve())
        if not info["is_success"] or any(env.data.warning.number):
            raise SystemExit(1)
    finally:
        env.close()


if __name__ == "__main__":
    main()
