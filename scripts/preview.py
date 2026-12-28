"""Cube Yaw 预览入口：场景预览（Mac 原生 MuJoCo）与策略回放（Linux mjlab）。

两种模式：

1. 场景预览（默认，不给 --checkpoint-file）：把 docs/GUIDE.md 第 5 节定义的
   B2_v4 + 立方体场景程序化组装出来（src/robots/b2_v4/spec.py：手腕摆位、
   双掌部碰撞盒、palm_frame 坐标系、碰撞掩码、地面灯光相机、25 mm/35 g
   立方体、home/pregrasp 关键帧），编译沉降后启动 MuJoCo 交互查看器。
   Mac 即可运行，不需要 mjlab/GPU。

2. 策略回放（--checkpoint-file 给出 ckpt 路径）：加载 PPO 检查点，回放
   Cube Yaw 任务训练结果。走项目的 mjlab 回放管线（utils.ppo_play），
   需要 Linux/CUDA（Pod），Mac 上会直接提示并退出。

命令示例：
    uv run scripts/preview.py                                      # 场景预览（默认 pregrasp 占位姿态，沉降 1.5 s）
    uv run scripts/preview.py --pose home                          # 五指伸直的关键帧
    uv run scripts/preview.py --settle 3000                        # 打开前多沉降 3 s，观察立方体稳定接触
    uv run scripts/preview.py --no-view --dump                     # 不开窗口：编译检查 + 导出 XML 供独立复核
    uv run scripts/preview.py --checkpoint-file ckpts/model.pt     # 回放训练结果（需 Linux/CUDA，等同 scripts/play.py）

参数：
    --checkpoint-file <路径>  PPO 检查点；给出即进入策略回放模式（Linux/CUDA），
                              其余场景参数被忽略，行为与 scripts/play.py 一致。
    --pose {home,pregrasp}    场景模式起始关键帧。均为占位姿态，正式抓取位由 P1 抓取缓存提供。
    --settle N                场景模式：启动查看器前先步进 N 个 1 ms 物理步（默认 1500；0 直接打开）。
    --dump                    场景模式：把派生 MJCF 导出到 outputs/preview_cube_yaw.xml；
                              网格写成绝对路径，dump 文件可被 mujoco.viewer 独立打开。
    --no-view                 场景模式：不打开查看器，只组装、编译并打印检查信息（无窗口验证用）。

场景模式查看器操作：拖拽旋转视角，Ctrl+拖拽平移；双击立方体可选中并施加外力；
左侧菜单可切换 Simulation-Running 暂停/继续、关键帧与渲染分组（掌部碰撞盒为半透明蓝）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# 兼容 editable 安装未包含新增 robots 包的情况（uv sync 重装后可去掉）
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

import mujoco  # noqa: E402
from robots.b2_v4.spec import build_spec, compile_scene  # noqa: E402

DEFAULT_DUMP_PATH = REPO_ROOT / "outputs" / "preview_cube_yaw.xml"
DEFAULT_TASK = "Mjlab-B2v4-Cube-Yaw"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=f"不给 --checkpoint-file 时为场景预览（Mac 可用）；给出时走 mjlab 策略回放（Linux/CUDA），默认任务 {DEFAULT_TASK}。",
    )
    parser.add_argument("--checkpoint-file", type=str, default=None,
                        help=f"PPO 检查点路径；给出即回放 {DEFAULT_TASK} 训练结果（Linux/CUDA）")
    parser.add_argument("--pose", choices=("home", "pregrasp"), default="pregrasp",
                        help="场景模式起始关键帧（均为占位姿态，正式抓取位待 P1 缓存）")
    parser.add_argument("--settle", type=int, default=1500,
                        help="场景模式：启动查看器前先步进的 1 ms 物理步数（默认 1500）")
    parser.add_argument("--dump", action="store_true",
                        help=f"场景模式：导出派生 MJCF 到 {DEFAULT_DUMP_PATH.relative_to(REPO_ROOT)}")
    parser.add_argument("--no-view", action="store_true", help="场景模式：不打开查看器")
    return parser.parse_args()


def play_checkpoint(checkpoint: str) -> int:
    """策略回放模式：复用项目 mjlab 回放管线（utils.ppo_play）。"""
    if sys.platform != "linux":
        print("策略回放需要 mjlab/torch（仅 Linux/CUDA 安装）。当前平台只能做场景预览。", file=sys.stderr)
        print(f"请在 Linux Pod 上运行：uv run scripts/preview.py --checkpoint-file {checkpoint}", file=sys.stderr)
        print(f"或使用回放入口：uv run scripts/play.py {DEFAULT_TASK} --checkpoint-file {checkpoint}", file=sys.stderr)
        return 2
    # 交给 utils.runtime 的标准入口（mjlab 栈按需加载，tyro 解析剩余参数）
    sys.argv = [str(Path(__file__).resolve()), DEFAULT_TASK, "--checkpoint-file", checkpoint]
    from utils.runtime import run_entry

    run_entry("playback", "utils.ppo_play")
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


def preview_scene(args: argparse.Namespace) -> int:
    spec = build_spec()
    if args.dump:
        spec.meshdir = str(REPO_ROOT / "model" / "B2_v4")  # 绝对路径，dump 可独立打开
    model, data = compile_scene(spec)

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

    if not args.no_view:
        from mujoco import viewer  # 子模块需显式导入

        viewer.launch(model=model, data=data)
    return 0


def main() -> int:
    args = parse_args()
    if args.checkpoint_file:
        return play_checkpoint(args.checkpoint_file)
    return preview_scene(args)


if __name__ == "__main__":
    raise SystemExit(main())
