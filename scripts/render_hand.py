"""Render a static Wuji hand preview as PNG without adding imaging dependencies."""

import argparse
import struct
import zlib
from pathlib import Path

import mujoco

from griprecover.robots.wuji import WujiHand


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--task", choices=("hand", "hold", "reorient"), default="hand")
    parser.add_argument(
        "--object", choices=("cube", "cylinder", "sphere"), default="cube"
    )
    args = parser.parse_args()
    if args.task == "reorient" and args.object != "cube":
        parser.error("Reorient currently supports the cube only")
    if args.task != "hand":
        from griprecover.envs.hold import HoldEnv

        if args.task == "reorient":
            from griprecover.envs.reorient import ReorientEnv

            env = ReorientEnv()
        else:
            env = HoldEnv(object_name=args.object)
        env.reset(seed=0)
        hand = env.hand
    else:
        hand = WujiHand()
    filename = "hold.png" if args.object == "cube" else f"hold_{args.object}.png"
    if args.task == "reorient":
        filename = "reorient.png"
    output = args.output or Path("outputs") / (
        filename if args.task != "hand" else "wuji_right.png"
    )
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [-0.07, 0, 0.23] if args.task != "hand" else [0, 0.01, 0.25]
    camera.distance = 0.5
    camera.azimuth = 130 if args.task != "hand" else 30
    camera.elevation = -35 if args.task != "hand" else -20
    option = mujoco.MjvOption()
    option.geomgroup[0] = 0
    width, height = 640, 480
    with mujoco.Renderer(hand.model, height=height, width=width) as renderer:
        renderer.update_scene(hand.data, camera=camera, scene_option=option)
        if args.task == "reorient":
            from griprecover.visualization import add_goal_box

            add_goal_box(renderer.scene, env)
        pixels = renderer.render()

    def chunk(kind: bytes, content: bytes) -> bytes:
        crc = zlib.crc32(kind + content) & 0xFFFFFFFF
        return struct.pack("!I", len(content)) + kind + content + struct.pack("!I", crc)

    scanlines = b"".join(b"\0" + row.tobytes() for row in pixels)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack("!2I5B", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(scanlines))
        + chunk(b"IEND", b"")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(png)
    print(output.resolve())


if __name__ == "__main__":
    main()
