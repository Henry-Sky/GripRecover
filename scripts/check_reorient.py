"""Check Reorient API and measure fixed-grasp behavior; no policy is trained."""

import argparse
import json
from pathlib import Path

from griprecover.envs.hold import HoldResetError
from griprecover.envs.reorient import ReorientEnv
from griprecover.evaluation.hold import run_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/reorient_check.json")
    )
    parser.add_argument("--check-api", action="store_true")
    args = parser.parse_args()
    if args.episodes <= 0 or args.seed < 0:
        parser.error("Invalid episode count or seed")
    env = ReorientEnv()
    if args.check_api:
        from gymnasium.utils.env_checker import check_env

        check_env(env, skip_render_check=True)
    rows = []
    for seed in range(args.seed, args.seed + args.episodes):
        try:
            _, reset_info = env.reset(seed=seed)
        except HoldResetError as error:
            rows.append(
                {
                    "seed": seed,
                    "reset_valid": False,
                    "is_success": False,
                    "reason": error.reason,
                }
            )
            continue
        while True:
            _, reward, terminated, truncated, info = env.step(env.reference_action)
            if terminated or truncated:
                break
        rows.append(
            {
                "seed": seed,
                "reset_valid": True,
                "target_angle_rad": reset_info["target_angle_rad"],
                "initial_orientation_error_rad": reset_info["orientation_error_rad"],
                "final_orientation_error_rad": info["orientation_error_rad"],
                "is_success": info["is_success"],
                "failed": info["failed"],
                "terminated": terminated,
                "truncated": truncated,
                "duration_s": info["elapsed_s"],
                "final_reward": reward,
                "mujoco_warning_counts": env.data.warning.number.tolist(),
            }
        )
        print(
            f"seed={seed} success={info['is_success']} final_orientation_error_rad={info['orientation_error_rad']:.4f}",
            flush=True,
        )
    report = {
        "complete": True,
        "metadata": run_metadata(),
        "config": env.reorient_config,
        "controller": "fixed grasp targets; no target-reaching policy",
        "episodes": rows,
        "successes": sum(row["is_success"] for row in rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Reorient fixed-grasp baseline: {report['successes']}/{args.episodes}; {args.output}"
    )
    if any(any(row.get("mujoco_warning_counts", [])) for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
