"""Cube Yaw 预览入口：场景预览与策略回放（Mac 原生 MuJoCo / Linux mjlab）。

两种模式：

1. 场景预览（默认，不给 --checkpoint-file）：把 docs/GUIDE.md 第 5 节定义的
   B2_v4 + 立方体场景程序化组装出来（model/config/b2v4/spec.py：手腕摆位、
   双掌部碰撞盒、palm_frame 坐标系、碰撞掩码、地面灯光相机、25 mm/35 g
   立方体、home/pregrasp 关键帧），编译沉降后启动 MuJoCo 交互查看器。
   Mac 即可运行，不需要 mjlab/GPU。

2. 策略回放（--checkpoint-file 给出 ckpt 路径）：加载 PPO 检查点回放
   Cube Yaw 训练结果。Mac：原生 MuJoCo + 临时 torch 复刻训练观察/动作
   契约（缓存抓取状态起步，可拖拽施力；torch 缺失时自动 uv run --with
   torch 自举）；Linux：走 mjlab 回放管线（pod.runners.ppo_play）。

命令示例：
    uv run scripts/preview.py                                      # 场景预览（默认 pregrasp 占位姿态，沉降 1.5 s）
    uv run scripts/preview.py --pose home                          # 五指伸直的关键帧
    uv run scripts/preview.py --settle 3000                        # 打开前多沉降 3 s，观察立方体稳定接触
    uv run scripts/preview.py --no-view --dump                     # 不开窗口：编译检查 + 导出 XML 供独立复核
    uv run scripts/preview.py --checkpoint-file ckpts/model.pt     # Mac 原生回放 / Linux mjlab 回放
    uv run scripts/preview.py --checkpoint-file ckpts/model.pt --grasp-config configs/five_finger_initial.json

参数：
    --checkpoint-file <路径>  PPO 检查点；Mac 使用原生回放，Linux 使用 mjlab 回放；
                              Mac 可用 --grasp-config 指定回放初值。
    --pose {home,pregrasp}    场景模式起始关键帧。均为占位姿态，正式抓取位由 P1 抓取缓存提供。
    --settle N                场景模式：启动查看器前先步进 N 个 1 ms 物理步（默认 1500；0 直接打开）。
    --dump                    场景模式：把派生 MJCF 导出到 outputs/preview/preview_cube_yaw.xml；
                              网格写成绝对路径，dump 文件可被 mujoco.viewer 独立打开。
    --no-view                 场景模式：不打开查看器，只组装、编译并打印检查信息（无窗口验证用）。

场景模式查看器操作：拖拽旋转视角，Ctrl+拖拽平移；双击立方体可选中并施加外力；
左侧菜单可切换 Simulation-Running 暂停/继续、关键帧与渲染分组（掌部碰撞盒为半透明蓝）。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

import numpy as np  # noqa: E402

import mujoco  # noqa: E402
from common.embodiment import default_embodiment  # noqa: E402
from hands import spec_module  # noqa: E402

DEFAULT_DUMP_PATH = REPO_ROOT / "outputs" / "preview" / "preview_cube_yaw.xml"
DEFAULT_TASK = "Mjlab-B2v4-Cube-Yaw"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=f"不给 --checkpoint-file 时为场景预览；给出时 Mac 原生回放、Linux mjlab 回放，默认任务 {DEFAULT_TASK}。",
    )
    parser.add_argument("--grasp-cache", "--grasp-config", dest="grasp_cache", type=Path, default=None,
                        help="本地抓取初值 JSON/npz；可单独预览或与 --checkpoint-file 一起回放")
    parser.add_argument("--embodiment", default=default_embodiment(),
                        help="手部代号，实现位于 model/config/<代号>/；默认取 configs/embodiment.yaml")
    parser.add_argument("--checkpoint-file", type=str, default=None,
                        help=f"PPO 检查点路径；给出即回放 {DEFAULT_TASK} 训练结果（Mac / Linux）")
    parser.add_argument("--pose", choices=("home", "pregrasp"), default="pregrasp",
                        help="场景模式起始关键帧（均为占位姿态，正式抓取位待 P1 缓存）")
    parser.add_argument("--settle", type=int, default=1500,
                        help="场景模式：启动查看器前先步进的 1 ms 物理步数（默认 1500）")
    parser.add_argument("--dump", action="store_true",
                        help=f"场景模式：导出派生 MJCF 到 {DEFAULT_DUMP_PATH.relative_to(REPO_ROOT)}")
    parser.add_argument("--no-view", action="store_true", help="场景模式：不打开查看器")
    return parser.parse_args()


def play_checkpoint(checkpoint: str, grasp_cache: Path | None = None, *, spec_mod,
                    no_view: bool = False, settle_steps: int = 1500) -> int:
    """策略回放模式。Mac：原生 MuJoCo + 临时 torch 复刻训练契约；Linux：mjlab 管线。"""
    if sys.platform != "linux":
        return _play_mac_native(checkpoint, grasp_cache, spec_mod=spec_mod,
                                no_view=no_view, settle_steps=settle_steps)
    if grasp_cache is not None:
        raise SystemExit("--grasp-config 与权重一起回放目前仅支持本地原生 MuJoCo")
    # 交给 common.runtime 的标准入口（mjlab 栈按需加载，tyro 解析剩余参数）
    sys.argv = [str(Path(__file__).resolve()), DEFAULT_TASK, "--checkpoint-file", checkpoint]
    from common.runtime import run_entry

    run_entry("playback", "pod.runners.ppo_play")
    return 0


def _ensure_torch() -> None:
    """torch 缺失时以 `uv run --with torch` 重启自身（临时环境，不改项目依赖）。"""
    try:
        import torch  # noqa: F401

        return
    except ImportError:
        pass
    if os.environ.get("_PREVIEW_TORCH_BOOTSTRAP") == "1":
        raise SystemExit("torch 自举失败：请在项目根目录用 uv 运行本脚本")
    env = {**os.environ, "_PREVIEW_TORCH_BOOTSTRAP": "1"}
    exe = "mjpython" if sys.platform == "darwin" else "python"  # macOS launch_passive 须 mjpython
    os.execvpe("uv", ["uv", "run", "--with", "torch", exe, str(Path(__file__).resolve()),
                      *sys.argv[1:]], env)


def _play_mac_native(checkpoint: str, grasp_cache: Path | None = None, *, spec_mod,
                     no_view: bool = False, settle_steps: int = 1500) -> int:
    """Mac 原生回放：复刻训练观察（关节角+命令 10 帧历史）与动作契约（±1/24 累计增量）。

    简化项：训练时的观察噪声 ±0.01 与 0–1 步延迟不复现（干净观察，幅度远小于信号）。
    """
    os.environ["_PREVIEW_CKPT"] = checkpoint
    if sys.platform == "darwin" and not no_view and Path(sys.executable).name != "mjpython" and not os.environ.get("_PREVIEW_MP"):
        import shutil

        mjpython = shutil.which("mjpython") or str(Path(sys.executable).parent / "mjpython")
        if Path(mjpython).exists():
            env = {**os.environ, "_PREVIEW_MP": "1", "_PREVIEW_CKPT": checkpoint}
            os.execve(mjpython, [mjpython, str(Path(__file__).resolve()),
                                 *sys.argv[1:]], env)
    _ensure_torch()
    import torch

    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    norm_mean, norm_std = sd["obs_normalizer._mean"].numpy(), sd["obs_normalizer._std"].numpy()
    w = [sd[f"mlp.{i}.weight"].numpy() for i in (0, 2, 4, 6)]
    b = [sd[f"mlp.{i}.bias"].numpy() for i in (0, 2, 4, 6)]

    from mac.actor_numpy import elu_actor_mean

    def actor(obs: np.ndarray) -> np.ndarray:
        return elu_actor_mean(obs, w, b, norm_mean, norm_std)

    return view_native_grasp(grasp_cache if grasp_cache is not None else
                             REPO_ROOT / "data/grasp" / f"{spec_mod.HAND_NAME}_grasp.npz",
                             actor, spec_mod=spec_mod,
                             no_view=no_view, settle_steps=settle_steps)


def view_native_grasp(cache_path, actor, *, spec_mod, no_view=False, settle_steps=1500):
    from queue import SimpleQueue
    import time
    from mac.native_playback import NativePlayback
    from mujoco import viewer

    spec = spec_mod.build_spec()
    if Path(cache_path).suffix == ".json":
        import json
        initial = json.loads(Path(cache_path).read_text())["preview_state"]
        cache = {key: np.asarray(value) for key, value in initial.items()}
    else:
        with np.load(cache_path) as source:
            cache = {key: source[key].copy() for key in source.files}
    if "physics_timestep" in cache:
        spec.option.timestep = float(cache["physics_timestep"][0])
    model, data = spec_mod.compile_scene(spec)
    replay = NativePlayback(model, data, cache, actor, fingers=spec_mod.FINGERS)
    if no_view:
        for _ in range(max(0, round(settle_steps / replay.substeps))):
            replay.step()
        print(f"候选抓取：t={data.time:.3f}s，物块世界位置={data.qpos[replay.cube_qadr:replay.cube_qadr+3].round(5)}")
        for name, force in cube_contacts(model, data):
            print(f"  {name}: {force:.4f} N")
        print("失败判定:", replay.failure_reason())
        return 0
    events = SimpleQueue()
    paused, frozen, speed, single_step = False, False, 1.0, False
    help_text = "R 复位 | 空格 暂停策略/恢复策略（暂停后 Control 滑条接管）| N 手动单步并冻结 | [ / ] 调速 | H 帮助"
    print(help_text)
    print(f"物理步长 {model.opt.timestep:g}s，{replay.substeps} 子步/控制，控制周期 {replay.control_period:g}s")
    with viewer.launch_passive(model, data, key_callback=events.put) as v:
        deadline = time.monotonic()
        while v.is_running():
            while not events.empty():
                key = events.get()
                if key in (ord("R"), ord("r")):
                    with v.lock():
                        replay.reset()
                    single_step = False
                    frozen = False
                    deadline = time.monotonic()
                    print("已恢复缓存抓取、命令与观察历史；" + ("手动控制" if paused else "策略控制"))
                elif key == 32:
                    if paused:
                        with v.lock():
                            replay.adopt_manual_target()
                    paused = not paused
                    frozen = False
                    deadline = time.monotonic()
                    print("策略已暂停：Control 滑条接管，物理继续运行" if paused else "策略已恢复：从当前手动目标继续")
                elif key in (ord("N"), ord("n")):
                    paused, frozen, single_step = True, True, True
                elif key in (ord("["), ord("]")):
                    speed = min(4.0, max(0.125, speed * (2 if key == ord("]") else 0.5)))
                    deadline = time.monotonic()
                    print(f"回放速度 {speed:g}x")
                elif key in (ord("H"), ord("h")):
                    print(help_text)
            if not frozen or single_step:
                with v.lock():
                    replay.step(policy_enabled=not paused)
                single_step = False
                reason = replay.failure_reason()
                if reason:
                    paused = True
                    frozen = True
                    print(f"{reason}，已暂停；R 复位，空格继续")
                deadline += replay.control_period / speed
            else:
                deadline = time.monotonic() + 0.02
            v.sync()
            time.sleep(max(0.0, deadline - time.monotonic()))

    return 0


def cube_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> list[tuple[str, float]]:
    """返回与 cube_geom 相关的接触对及接触力大小（用于落掌检查）。"""
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
    pairs = []
    for i in range(data.ncon):
        con = data.contact[i]
        if con.geom1 == cube_id or con.geom2 == cube_id:
            other = con.geom2 if con.geom1 == cube_id else con.geom1
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other) or "?"
            force_frame = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, force_frame)
            pairs.append((name, float(np.linalg.norm(force_frame))))
    return pairs


def preview_scene(args: argparse.Namespace, spec_mod) -> int:
    spec = spec_mod.build_spec()
    if args.dump:
        spec.meshdir = str(spec_mod.MODEL_DIR)  # 绝对路径，dump 可独立打开
    model, data = spec_mod.compile_scene(spec)

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, args.pose)
    if key_id < 0:
        raise SystemExit(f"关键帧 '{args.pose}' 不存在")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    for _ in range(args.settle):
        mujoco.mj_step(model, data)
    if not np.isfinite(data.qpos).all():
        raise SystemExit("沉降后出现非有限状态，物理配置异常")

    contacts = cube_contacts(model, data)
    print(f"场景编译通过: nq={model.nq} nv={model.nv} nu={model.nu} "
          f"nbody={model.nbody} ngeom={model.ngeom} nkey={model.nkey}")
    print(f"姿态 '{args.pose}' 沉降 {args.settle} 步 ({args.settle * 0.001:.2f} s): "
          f"cube 位姿 pos={np.round(data.qpos[-7:-4], 4).tolist()} "
          f"ncon={data.ncon}")
    for name, force in contacts:
        print(f"  接触: cube_geom <-> {name}  接触力 ~{force:.3f} N")
    if not contacts:
        print("  [警告] 立方体无接触——检查掌部碰撞盒位置与掩码")

    if args.dump:
        DEFAULT_DUMP_PATH.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_DUMP_PATH.write_text(spec.to_xml())
        print(f"已导出: {DEFAULT_DUMP_PATH}")

    if args.no_view:
        return 0
    from queue import SimpleQueue
    import json
    import time
    from mac.native_playback import capture_state
    from mujoco import viewer

    save_path = REPO_ROOT / "configs" / f"{spec_mod.HAND_NAME}_manual_initial.json"
    paused = False
    help_text = ("拖拽旋转视角，双击物块选中后可拖动施力；Control 滑条发关节目标（暂停时改动在恢复后生效）| "
                 "R 复位到关键帧并重新沉降 | 空格 暂停/继续物理 | S 保存当前状态为初始化配置 | H 帮助")
    print(help_text)
    events = SimpleQueue()
    with viewer.launch_passive(model, data, key_callback=events.put) as v:
        deadline = time.monotonic()
        while v.is_running():
            while not events.empty():
                key = events.get()
                if key in (ord("R"), ord("r")):
                    mujoco.mj_resetDataKeyframe(model, data, key_id)
                    mujoco.mj_forward(model, data)
                    for _ in range(args.settle):
                        mujoco.mj_step(model, data)
                    paused = False
                    print(f"已复位到关键帧 '{args.pose}' 并沉降 {args.settle} 步")
                elif key == 32:
                    paused = not paused
                    print("物理已暂停（摆姿态后按 S 保存）" if paused else "物理继续")
                elif key in (ord("S"), ord("s")):
                    try:
                        state = {k: v.tolist() for k, v in
                                 capture_state(model, data, spec_mod.FINGERS).items()}
                        state["cube_size"] = [spec_mod.CUBE_HALF_SIZE]
                        state["physics_timestep"] = [float(model.opt.timestep)]
                        state["seeds"] = [0]
                        payload = {
                            "description": f"手动配置的 {spec_mod.HAND_NAME} 初始化姿态（preview 场景 S 键保存）",
                            "joint_order": "thumb,index,middle,ring,little; each J1..J4",
                            "preview_state": state,
                        }
                        save_path.parent.mkdir(parents=True, exist_ok=True)
                        save_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
                        print(f"已保存当前状态 -> {save_path.relative_to(REPO_ROOT)}"
                              f"（回放：--grasp-config {save_path.name}）")
                    except Exception as error:  # 保存失败不关闭查看器
                        print(f"保存失败: {error}")
                elif key in (ord("H"), ord("h")):
                    print(help_text)
            if not paused:
                mujoco.mj_step(model, data)
            deadline += model.opt.timestep
            v.sync()
            time.sleep(max(0.0, deadline - time.monotonic()))
    return 0


def main() -> int:
    args = parse_args()
    if sys.platform == "darwin" and not args.no_view and not os.environ.get("_PREVIEW_MP"):
        import shutil

        executable = shutil.which("mjpython") or str(Path(sys.executable).parent / "mjpython")
        if not Path(executable).is_file():
            raise SystemExit("macOS 查看器需要 mjpython，请执行 uv sync 后重试")
        os.execve(executable,
                  [executable, str(Path(__file__).resolve()), *sys.argv[1:]],
                  {**os.environ, "_PREVIEW_MP": "1"})
    spec_mod = spec_module(args.embodiment)
    if args.checkpoint_file:
        return play_checkpoint(args.checkpoint_file, args.grasp_cache, spec_mod=spec_mod,
                               no_view=args.no_view, settle_steps=args.settle)
    if args.grasp_cache is not None:
        return view_native_grasp(args.grasp_cache, lambda obs: np.zeros(4 * len(spec_mod.FINGERS)),
                                 spec_mod=spec_mod, no_view=args.no_view, settle_steps=args.settle)
    return preview_scene(args, spec_mod)


if __name__ == "__main__":
    raise SystemExit(main())
