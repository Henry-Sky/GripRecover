"""Control Wuji joints with the right-side Control sliders; macOS uses mjpython."""

import argparse
import threading
import time

import mujoco
import mujoco.viewer

from griprecover.robots.wuji import WujiHand


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seconds", type=float, default=0, help="0: until window closes"
    )
    parser.add_argument("--task", choices=("hand", "hold", "reorient"), default="hand")
    parser.add_argument(
        "--object", choices=("cube", "cylinder", "sphere"), default="cube"
    )
    parser.add_argument("--variation", default="nominal")
    parser.add_argument("--seed", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="Automatically sweep joints")
    mode.add_argument("--static", action="store_true", help="Lock the initial pose")
    args = parser.parse_args()
    if args.seconds < 0:
        parser.error("--seconds must be non-negative")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.task != "hand" and args.demo:
        parser.error("--demo is for the bare hand; --static only holds grasp targets")
    if args.task == "reorient" and args.object != "cube":
        parser.error("Reorient currently supports the cube only")
    env = None
    if args.task != "hand":
        from griprecover.envs.hold import HoldEnv

        if args.task == "reorient":
            from griprecover.envs.reorient import ReorientEnv

            env = ReorientEnv(variation=args.variation)
        else:
            env = HoldEnv(object_name=args.object, variation=args.variation)
        _, info = env.reset(seed=args.seed)
        hand = env.hand
        static_targets = env.grasp_targets
        print(
            f"Hold {args.object}/{args.variation}: {info['contact_fingers']} fingers in contact. G: restore grasp."
        )
        if args.task == "reorient":
            print(
                "Cyan translucent box: target pose. Match it using the Control sliders."
            )
    else:
        hand = WujiHand()
        static_targets = hand.home
    reset_requested = threading.Event()

    def on_key(key: int) -> None:
        if key == ord("G"):
            reset_requested.set()

    if not (args.demo or args.static):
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
            if reset_requested.is_set():
                if env is not None:
                    env.reset(seed=args.seed)
                else:
                    hand.reset()
                reset_requested.clear()
            # Import slider changes before stepping. Manual mode keeps data.ctrl.
            viewer.sync()
            if args.demo:
                hand.step(hand.demo_action(hand.data.time))
            elif args.static:
                hand.step(hand.targets_to_action(static_targets))
            else:
                hand.step()
            if args.task == "reorient":
                from griprecover.visualization import add_goal_box

                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                    add_goal_box(viewer.user_scn, env)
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
