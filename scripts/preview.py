"""Control Wuji joints with the right-side Control sliders; macOS uses mjpython."""

import argparse
import json
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer

from griprecover.robots.wuji import WujiHand


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seconds", type=float, default=0, help="0: until window closes"
    )
    parser.add_argument(
        "--task", choices=("hand", "hold", "reorient", "rotate"), default="hand"
    )
    parser.add_argument(
        "--object", choices=("cube", "cylinder", "sphere"), default="cube"
    )
    parser.add_argument("--variation", default="nominal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--goal-style", choices=("outline", "solid", "hidden"), default="outline"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="Automatically sweep joints")
    mode.add_argument("--static", action="store_true", help="Lock the initial pose")
    mode.add_argument(
        "--replay", action="store_true", help="Replay the known seed-0 Reorient example"
    )
    mode.add_argument("--checkpoint", type=Path, help="Run a saved PPO bundle")
    args = parser.parse_args()
    if args.seconds < 0:
        parser.error("--seconds must be non-negative")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.task != "hand" and args.demo:
        parser.error("--demo is for the bare hand; --static only holds grasp targets")
    if args.task in ("reorient", "rotate") and args.object != "cube":
        parser.error("Reorient currently supports the cube only")
    if args.replay and (
        args.task != "reorient" or args.seed != 0 or args.variation != "nominal"
    ):
        parser.error(
            "--replay requires --task reorient, --seed 0 and nominal variation"
        )
    if args.checkpoint and args.task == "hand":
        parser.error("--checkpoint requires a task environment")
    env = None
    replay = None
    policy = None
    automatic_done = False
    if args.task != "hand":
        from griprecover.envs.tasks import make_task

        cfg = {
            "task": args.task,
            "task_config": f"configs/tasks/{args.task}.yaml",
            "variation": args.variation,
            "object": args.object,
        }
        if args.checkpoint:
            saved = json.loads((args.checkpoint / "manifest.json").read_text())
            cfg = saved["training_config"].copy()
            if cfg.get("task", "reorient") != args.task:
                parser.error("Checkpoint task does not match --task")
            cfg["variation"] = args.variation
        env = make_task(cfg)
        observation, info = env.reset(seed=args.seed)
        hand = env.hand
        static_targets = env.grasp_targets
        print(
            f"{args.task.capitalize()} {args.object}/{args.variation}: {info['contact_fingers']} fingers in contact. G: restore grasp."
        )
        if args.task == "reorient":
            print("One physical cube. Cyan outline: target pose. T: show/hide target.")
        if args.replay:
            from griprecover.policies.reorient_replay import ReorientReplay

            replay = ReorientReplay(env, seed=args.seed)
            print(
                "Automatic joint trajectory: overrides sliders. G: replay from reset."
            )
            print("One known initial state and goal; not a trained policy.")
        if args.checkpoint:
            from griprecover.policies.ppo import FrozenPPOPolicy

            policy = FrozenPPOPolicy(args.checkpoint, env)
            print("PPO checkpoint: deterministic actions; normalization frozen.")
            print("Automatic control overrides sliders. G: restart from the same seed.")
    else:
        hand = WujiHand()
        static_targets = hand.home
    reset_requested = threading.Event()
    goal_toggle_requested = threading.Event()
    goal_visible = args.goal_style != "hidden"

    def on_key(key: int) -> None:
        if key == ord("G"):
            reset_requested.set()
        elif key == ord("T"):
            goal_toggle_requested.set()

    if not (args.demo or args.static or args.replay or args.checkpoint):
        print(
            "Manual control: expand Control in the right panel and drag actuator sliders."
        )
        print("Sliders set joint targets in radians. Close the window to exit.")
    with mujoco.viewer.launch_passive(
        hand.model,
        hand.data,
        show_left_ui=True,
        show_right_ui=True,
        key_callback=on_key,
    ) as viewer:
        viewer.cam.lookat[:] = [-0.07, 0, 0.23] if env else [0, 0.01, 0.25]
        viewer.cam.distance = 0.5
        viewer.cam.azimuth = 130 if env else 30
        viewer.cam.elevation = -35 if env else -20
        viewer.opt.geomgroup[0] = 0  # Hide duplicate collision meshes.
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        start = time.monotonic()
        deadline = start
        while viewer.is_running():
            elapsed = time.monotonic() - start
            if args.seconds and elapsed >= args.seconds:
                break
            if goal_toggle_requested.is_set():
                goal_visible = not goal_visible
                goal_toggle_requested.clear()
            if reset_requested.is_set():
                if env is not None:
                    observation, _ = env.reset(seed=args.seed)
                    automatic_done = False
                    if replay is not None:
                        replay = ReorientReplay(env, seed=args.seed)
                else:
                    hand.reset()
                reset_requested.clear()
            # Import slider changes before stepping. Manual mode keeps data.ctrl.
            viewer.sync()
            if replay is not None or policy is not None:
                if not automatic_done:
                    observation, _, terminated, truncated, info = env.step(
                        replay.action(env.elapsed_steps)
                        if replay is not None
                        else policy.action(observation)
                    )
                    automatic_done = terminated or truncated
                    if automatic_done:
                        print(
                            f"Automatic episode ended: success={info['is_success']}, "
                            f"time={info['elapsed_s']:.2f}s, "
                            f"error={info['orientation_error_rad']:.4f} rad. "
                            "Display paused. G: restart."
                        )
            elif args.demo:
                hand.step(hand.demo_action(hand.data.time))
            elif args.static:
                hand.step(hand.targets_to_action(static_targets))
            else:
                hand.step()
            if args.task == "reorient":
                from griprecover.visualization import add_goal_box, add_goal_outline

                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                    if goal_visible:
                        draw = (
                            add_goal_box
                            if args.goal_style == "solid"
                            else add_goal_outline
                        )
                        draw(viewer.user_scn, env)
            viewer.sync()
            deadline += hand.control_timestep
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            else:
                deadline = time.monotonic()
    if env is not None:
        env.close()


if __name__ == "__main__":
    main()
