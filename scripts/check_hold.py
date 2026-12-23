"""Evaluate the scripted Hold reference on fixed reset seeds, without training."""

import argparse
import importlib.metadata
import json
import subprocess
from pathlib import Path

from griprecover.envs.hold import HoldEnv
from griprecover.robots.wuji import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/hold_check.json"))
    parser.add_argument("--check-api", action="store_true")
    parser.add_argument(
        "--object", choices=("cube", "cylinder", "sphere"), default="cube"
    )
    parser.add_argument("--variation", default="nominal")
    args = parser.parse_args()
    if args.episodes <= 0 or args.seed < 0:
        parser.error("--episodes must be positive and --seed non-negative")
    env = HoldEnv(object_name=args.object, variation=args.variation)
    if args.check_api:
        from gymnasium.utils.env_checker import check_env

        check_env(env, skip_render_check=True)
    episodes = []
    trajectory = []
    for index in range(args.episodes):
        seed = args.seed + index
        obs, reset_info = env.reset(seed=seed)
        max_position_error = 0.0
        min_contact_fingers = 5
        min_contact_distance = 0.0
        max_linear_speed = 0.0
        steps = 0
        while True:
            obs, reward, terminated, truncated, info = env.step(env.reference_action)
            steps += 1
            max_position_error = max(max_position_error, info["position_error_m"])
            max_linear_speed = max(max_linear_speed, info["linear_speed_m_s"])
            min_contact_fingers = min(min_contact_fingers, info["contact_fingers"])
            min_contact_distance = min(
                min_contact_distance, info["contacts"]["min_object_contact_distance_m"]
            )
            if index == 0:
                trajectory.append(
                    {
                        "elapsed_s": info["elapsed_s"],
                        "object_position_palm_m": obs["state"][40:43].tolist(),
                        "contact_mask": obs["contact_mask"].tolist(),
                        "normal_force_n": obs["normal_force"].tolist(),
                        "stable_duration_s": info["stable_duration_s"],
                        "reward": reward,
                    }
                )
            if terminated or truncated:
                break
        episodes.append(
            {
                "seed": seed,
                "steps": steps,
                "duration_s": info["elapsed_s"],
                "is_success": info["is_success"],
                "terminated": terminated,
                "truncated": truncated,
                "failed": info["failed"],
                "initial_object_penetration_m": reset_info[
                    "initial_object_penetration_m"
                ],
                "max_position_error_m": max_position_error,
                "final_orientation_error_rad": info["orientation_error_rad"],
                "min_contact_fingers": min_contact_fingers,
                "min_object_contact_distance_m": min_contact_distance,
                "max_linear_speed_m_s": max_linear_speed,
                "mujoco_warning_counts": env.data.warning.number.tolist(),
            }
        )
        print(
            f"seed={seed} success={info['is_success']} steps={steps} max_position_error_m={max_position_error:.6f}",
            flush=True,
        )
    successes = sum(episode["is_success"] for episode in episodes)
    manifest = json.loads((ROOT / "assets/hands/wuji/source.json").read_text())
    git_commit = None
    if (ROOT / ".git").exists():
        git_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if git_result.returncode == 0:
            git_commit = git_result.stdout.strip()
    report = {
        "controller": "constant scripted grasp position targets; no learned policy",
        "scope": "engineering smoke test on configured reset noise, not recovery evaluation",
        "git_commit": git_commit,
        "upstream_revision": manifest["revision"],
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("mujoco", "numpy", "gymnasium", "griprecover")
        },
        "config": env.config,
        "object": args.object,
        "variation": args.variation,
        "control_interface": {
            "schema": "hold-v1",
            "joint_order": list(env.hand.joint_names),
            "action": "absolute joint position targets normalized to [-1, 1]",
            "physics_timestep_s": env.model.opt.timestep,
            "control_substeps": env.hand.substeps,
            "quaternion_order": "wxyz",
            "observation_frame": "fixed palm frame",
        },
        "episodes": episodes,
        "successes": successes,
        "episode_count": args.episodes,
        "first_episode_trajectory": trajectory,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    env.close()
    print(f"Hold smoke test: {successes}/{args.episodes}; report: {args.output}")
    if successes != args.episodes or any(
        any(episode["mujoco_warning_counts"]) for episode in episodes
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
