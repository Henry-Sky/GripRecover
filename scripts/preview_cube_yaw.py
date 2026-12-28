"""Cube Yaw 场景仿真预览（Mac 原生 MuJoCo，无需 mjlab/GPU）。

把 docs/GUIDE.md 第 5 节定义的 B2_v4 + 立方体场景程序化组装出来
（src/robots/b2_v4/spec.py：手腕摆位、双掌部碰撞盒、palm_frame 坐标系、
碰撞掩码、地面灯光相机、25 mm/35 g 立方体、home/pregrasp 关键帧），
编译并沉降后启动 MuJoCo 交互查看器，用于肉眼核对手部形态、掌部
碰撞盒位置和立方体落掌效果。

命令示例：
    uv run scripts/preview_cube_yaw.py                    # 打开查看器（默认 pregrasp 姿态，先沉降 1.5 s）
    uv run scripts/preview_cube_yaw.py --pose home        # 五指伸直的关键帧
    uv run scripts/preview_cube_yaw.py --settle 3000      # 打开前多沉降 3 s，观察立方体稳定接触
    uv run scripts/preview_cube_yaw.py --no-view --dump   # 不开窗口：编译检查 + 导出 XML 供独立复核

参数：
    --pose {home,pregrasp}  起始关键帧。两者均为占位姿态，正式抓取位由 P1 全状态抓取缓存提供。
    --settle N              启动查看器前先步进 N 个 1 ms 物理步，让立方体落稳（默认 1500；0 表示直接打开）。
    --dump                  把派生后的 MJCF 导出到 outputs/preview_cube_yaw.xml；
                            网格路径写成绝对路径，dump 文件可被 mujoco.viewer 独立打开。
    --no-view               不打开查看器，只组装、编译并打印场景检查信息（无窗口环境验证用）。

查看器操作：拖拽旋转视角，Ctrl+拖拽平移；双击立方体可选中并施加外力；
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pose", choices=("home", "pregrasp"), default="pregrasp",
                        help="起始关键帧（均为占位姿态，正式抓取位待 P1 缓存）")
    parser.add_argument("--settle", type=int, default=1500,
                        help="启动查看器前先步进的 1 ms 物理步数（默认 1500）")
    parser.add_argument("--dump", action="store_true",
                        help=f"导出派生 MJCF 到 {DEFAULT_DUMP_PATH.relative_to(REPO_ROOT)}")
    parser.add_argument("--no-view", action="store_true", help="不打开查看器")
    return parser.parse_args()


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


def main() -> int:
    args = parse_args()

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


if __name__ == "__main__":
    raise SystemExit(main())
