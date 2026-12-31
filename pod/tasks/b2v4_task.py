# SPDX-License-Identifier: Apache-2.0
"""注册 Mjlab-B2v4-Cube-Yaw 任务（仅 Linux/mjlab 环境；common.task_registry 按文件名发现）。"""

from __future__ import annotations

import sys
from pathlib import Path

if sys.platform != "linux":  # mjlab 栈仅 Linux 安装；Mac 上本模块为空操作
    pass
else:
    from mjlab.tasks.registry import register_mjlab_task

    from pod.tasks.cube_yaw.cfg import make_cube_yaw_env_cfg
    from common.embodiment import default_embodiment
    from pod.runners.ppo_cfg import cube_yaw_ppo_cfg
    from hands import entity_module

    _entity = entity_module(default_embodiment())

    GRASP_CACHE = Path(__file__).resolve().parents[2] / "data" / "grasp" / "b2v4_grasp.npz"
    # P1 物理预检按实际接触峰值修正（GUIDE 5.6：不得照搬 55/600）
    NCONMAX, NJMAX = 128, 1024

    def b2v4_cube_yaw_env_cfg(play: bool = False):
        if not GRASP_CACHE.is_file():
            raise RuntimeError(
                f"抓取缓存不存在: {GRASP_CACHE}。先生成: uv run python scripts/generate_grasp_cache.py --count 100 --audit"
            )
        return make_cube_yaw_env_cfg(
            robot_cfg=_entity.robot_cfg(),
            cube_cfg=_entity.object_cfg(),
            grasp_cache_file=str(GRASP_CACHE),
            palm_body_name="palm",
            palm_center_geom_expr="palm_collision_.*",
            fingertip_geom_expr=".*_contact_.*",
            minimum_height=0.14,  # B2_v4 场景掉落高度适配（GUIDE 5.8）
            nconmax=NCONMAX,
            njmax=NJMAX,
            effort_limit=0.5,
            direction=-1,  # 首版固定顺时针
            play=play,
            domain_randomization=not play,
        )

    register_mjlab_task(
        task_id="Mjlab-B2v4-Cube-Yaw",
        env_cfg=b2v4_cube_yaw_env_cfg(),
        play_env_cfg=b2v4_cube_yaw_env_cfg(play=True),
        rl_cfg=cube_yaw_ppo_cfg(),
    )
