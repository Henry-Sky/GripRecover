# SPDX-License-Identifier: Apache-2.0
"""B2_v4 与立方体的 mjlab EntityCfg 构建（Linux/mjlab 侧，P1）。

派生规则与 model/config/b2v4/spec.py（原生 MuJoCo 版）一致：读哈希锁定的
teleop.xml，删自带位置执行器（改由 IdealPdActuatorCfg 逐关节定义，GUIDE 5.3），
补掌部双碰撞盒与 palm_frame 坐标系，指胶囊 conaffinity 补 32|64（GUIDE 5.4）。
手腕世界摆位由 EntityCfg.init_state 承担（GUIDE 5.5：pos=(0,0,0.2)，
rot(wxyz)=(0,0,0.7071,0.7071) 掌心朝上）；地面与灯光由 Scene/terrain 提供。
"""

from __future__ import annotations

import mujoco
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from hands.b2v4.spec import (
    CAPSULE_CONAFFINITY_EXTRA,
    CUBE_HALF_SIZE,
    CUBE_MASS,
    FINGERS,
    FRICTION,
    MASK_OBJECT_CONAFFINITY as CUBE_CONAFFINITY,
    MASK_OBJECT_CONTYPE as CUBE_CONTYPE,
    MASK_PALM_CONAFFINITY as PALM_CONAFFINITY,
    MASK_PALM_CONTYPE as PALM_CONTYPE,
    MODEL_DIR,
    PALM_BOXES,
)

# GUIDE 5.3 资产执行器值：kp=0.35, kv=0.012, ±0.5 N·m
KP, KV, EFFORT = 0.35, 0.012, 0.5
SQ2 = float(0.5**0.5)


def get_hand_spec() -> mujoco.MjSpec:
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


def robot_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.2),
            rot=(0.0, 0.0, SQ2, SQ2),
            joint_vel={".*": 0.0},
        ),
        spec_fn=get_hand_spec,
        articulation=EntityArticulationInfoCfg(actuators=JOINT_ACTUATORS),
    )


def get_object_spec() -> mujoco.MjSpec:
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


def object_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.28)),
        spec_fn=get_object_spec,
    )
