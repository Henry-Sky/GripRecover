# SPDX-License-Identifier: Apache-2.0
"""B2_v4 与立方体的 mjlab EntityCfg 构建（Linux/mjlab 侧，P1）。

派生规则与 src/robots/b2_v4/spec.py（Mac 预览版）一致：读哈希锁定的
teleop.xml，删自带位置执行器（改由 IdealPdActuatorCfg 逐关节定义，GUIDE 5.3），
补掌部双碰撞盒与 palm_frame 坐标系，指胶囊 conaffinity 补 32|64（GUIDE 5.4）。
手腕世界摆位由 EntityCfg.init_state 承担（GUIDE 5.5：pos=(0,0,0.2)，
rot(wxyz)=(0,0,0.7071,0.7071) 掌心朝上）；地面与灯光由 Scene/terrain 提供。
"""

from __future__ import annotations

import mujoco
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[3] / "model" / "B2_v4"

# GUIDE 5.3 资产执行器值：kp=0.35, kv=0.012, ±0.5 N·m
KP, KV, EFFORT = 0.35, 0.012, 0.5
FINGERS = ("thumb", "index", "middle", "ring", "little")

# GUIDE 5.4 碰撞掩码
PALM_CONTYPE, PALM_CONAFFINITY = 64, 63
CAPSULE_CONAFFINITY_EXTRA = 32 | 64  # 物体(32)与掌部(64)位
CUBE_CONTYPE, CUBE_CONAFFINITY = 32, 223

# GUIDE 5.4 掌部碰撞盒（base_link 局部 pos / 半尺寸，m）
PALM_BOXES = (
    ("palm_collision_main", (0.0, 0.0, 0.0085), (0.044, 0.018, 0.0335)),
    ("palm_collision_root", (0.0, -0.003, -0.0335), (0.044, 0.015, 0.0085)),
)
FRICTION = (0.65, 0.01, 0.001)
SQ2 = float(0.5**0.5)

# GUIDE 5.6 立方体：半边长 25 mm、35 g
CUBE_HALF_SIZE = 0.025
CUBE_MASS = 0.035


def get_b2v4_spec() -> mujoco.MjSpec:
    """零参 spec_fn：每次调用返回派生后的新鲜 spec。"""
    spec = mujoco.MjSpec.from_file(str(MODEL_DIR / "teleop.xml"))

    # 删除资产自带的位置执行器，由 mjlab IdealPdActuatorCfg 重定义（GUIDE 5.3）
    for actuator in list(spec.actuators):
        spec.delete(actuator)

    base = next(b for b in spec.bodies if b.name == "base_link")
    palm = base.add_body(name="palm", pos=[0.0, 0.0, 0.0])
    for name, pos, size in PALM_BOXES:
        palm.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=list(pos),
            size=list(size),
            rgba=[0.30, 0.55, 1.00, 0.35],
            contype=PALM_CONTYPE,
            conaffinity=PALM_CONAFFINITY,
            friction=list(FRICTION),
            condim=3,
        )
    palm.add_site(
        name="palm_frame",
        size=[0.004, 0.0, 0.0],
        quat=[0.0, 0.0, SQ2, SQ2],  # 补偿 base_link 旋转，与世界轴对齐（GUIDE 5.5）
        rgba=[0.20, 1.00, 0.20, 0.60],
    )

    for geom in spec.geoms:
        if geom.name.endswith(("_contact_2", "_contact_3", "_contact_4")):
            geom.conaffinity |= CAPSULE_CONAFFINITY_EXTRA
    return spec


JOINT_ACTUATORS = tuple(
    IdealPdActuatorCfg(
        target_names_expr=(f"{finger}_J{j}_joint",),
        stiffness=KP,
        damping=KV,
        effort_limit=EFFORT,
    )
    for finger in FINGERS
    for j in (1, 2, 3, 4)
)


def b2v4_robot_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.2),
            rot=(0.0, 0.0, SQ2, SQ2),
            joint_vel={".*": 0.0},
        ),
        spec_fn=get_b2v4_spec,
        articulation=EntityArticulationInfoCfg(actuators=JOINT_ACTUATORS),
    )


def get_cube_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="cube")
    body.add_freejoint()
    body.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[CUBE_HALF_SIZE] * 3,
        mass=CUBE_MASS,
        rgba=[0.90, 0.35, 0.10, 1.0],
        contype=CUBE_CONTYPE,
        conaffinity=CUBE_CONAFFINITY,
        friction=list(FRICTION),
        condim=3,
    )
    return spec


def b2v4_cube_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.28)),
        spec_fn=get_cube_spec,
    )
