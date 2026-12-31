"""B2_v4 实体适配与 Cube Yaw 场景的程序化组装（P1 spec_fn 的原生 MuJoCo 版）。

按 docs/GUIDE.md 第 5 节，把哈希锁定的 `model/b2v4/teleop.xml` 读入
`mujoco.MjSpec` 在内存中派生，不修改、不回写原始资产（CONSTRAINTS.md 第 51 行）：

- 手腕摆位：`base_link` 置于世界 (0, 0, 0.2) m，四元数 (w,x,y,z)=(0,0,0.7071,0.7071)，掌心朝上；
- 掌部碰撞：`palm` body 下两个盒（`palm_collision_main` / `palm_collision_root`），
  尺寸取 GUIDE 5.4 表格，命名同时满足 mdp 侧 `palm_center_geom_expr="palm_collision_.*"`；
- 掌部坐标系：`palm_frame` site，原点同 `base_link`，与世界轴对齐，掌心法线 +z；
- 碰撞掩码：掌盒 64/63，物体 32/223，地面 128/32，指胶囊 conaffinity 补 32|64；
- 场景：地面、灯光、侧视相机、25 mm 半边长 35 g 立方体（freejoint，`cube`/`cube_geom`）；
- 关键帧：`home`（伸直）与 `pregrasp`（占位抓取姿态，正式位姿待 P1 抓取缓存）。

资产的 20 个位置执行器（kp=0.35, kv=0.012, ±0.5 N·m）原样保留以便本地预览；
接入 mjlab 时由 `IdealPdActuatorCfg` 重定义（GUIDE 5.3），届时在加载方删除。

用法（另见 scripts/preview.py）：
    from hands.b2v4.spec import build_spec, compile_scene
    spec = build_spec()
    model, data = compile_scene(spec)
"""

from __future__ import annotations

import mujoco
import numpy as np
from pathlib import Path

# 资产与文件位置
MODEL_XML = "teleop.xml"
HAND_NAME = Path(__file__).resolve().parents[0].name
MODEL_DIR = Path(__file__).resolve().parents[2] / "asset" / HAND_NAME

# GUIDE 5.5：手腕摆位与掌部坐标系
HAND_POS = (0.0, 0.0, 0.2)
HAND_QUAT_WXYZ = (0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5))  # 掌部系到 base_link 系的映射 (x,y,z)_base=(-x,z,y)_palm
PALM_FRAME_QUAT_WXYZ = HAND_QUAT_WXYZ  # 180° 旋转自逆，补偿后 palm_frame 与世界轴对齐

# GUIDE 5.4：碰撞掩码
MASK_PALM_CONTYPE, MASK_PALM_CONAFFINITY = 64, 63
MASK_OBJECT_CONTYPE, MASK_OBJECT_CONAFFINITY = 32, 223
MASK_FLOOR_CONTYPE, MASK_FLOOR_CONAFFINITY = 128, 32
CAPSULE_CONAFFINITY_EXTRA = 32 | 64  # 指胶囊在资产掩码上补物体与掌部位

# GUIDE 5.6：物理与场景参数
FRICTION = (0.65, 0.01, 0.001)  # 滑动 / 扭转 / 滚动
SOLREF = (0.006, 1.0)  # GUIDE 5.6 接触参数（资产胶囊已带，掌盒/cube 需显式设置）
CUBE_HALF_SIZE = 0.025  # m，半边长 25 mm
CUBE_MASS = 0.035  # kg，35 g
CUBE_START = (0.0, 0.0, 0.26)  # 掌面上方约 1 cm，预览用自由落体落掌

# GUIDE 5.4：两个掌部碰撞盒，base_link 局部 pos / 半尺寸（m），已按掌部系内缩 2 mm 换算
PALM_BOXES = (
    ("palm_collision_main", (0.0, 0.0, 0.0085), (0.044, 0.018, 0.0335)),
    ("palm_collision_root", (0.0, -0.003, -0.0335), (0.044, 0.015, 0.0085)),
)

FINGERS = ("thumb", "index", "middle", "ring", "little")

# 占位预览姿态：数值无标定依据，正式抓取位由 P1 全状态抓取缓存提供。
# 小指 J1 局部转轴虽为 (0,0,-1)（GUIDE 5.2），但指根 body 的 euler 翻转已补偿，
# 实测数值符号与其他指一致：正角度同为向上卷过掌心，负角度撞 -0.175 限位。
PREGRASP_CTRL: dict[str, float] = {
    "thumb_J1_joint": 0.45, "thumb_J2_joint": 0.15, "thumb_J3_joint": 0.55, "thumb_J4_joint": 0.35,
    "index_J1_joint": 0.55, "index_J3_joint": 0.75, "index_J4_joint": 0.50,
    "middle_J1_joint": 0.55, "middle_J3_joint": 0.75, "middle_J4_joint": 0.50,
    "ring_J1_joint": 0.55, "ring_J3_joint": 0.75, "ring_J4_joint": 0.50,
    "little_J1_joint": 0.55, "little_J3_joint": 0.75, "little_J4_joint": 0.50,
}


def _body(spec: mujoco.MjSpec, name: str) -> mujoco.MjsBody:
    for body in spec.bodies:
        if body.name == name:
            return body
    raise KeyError(f"body '{name}' not in spec")


def build_spec(
    *,
    cube_half_size: float = CUBE_HALF_SIZE,
    cube_mass: float = CUBE_MASS,
    hand_pos: tuple[float, float, float] = HAND_POS,
    cube_start: tuple[float, float, float] = CUBE_START,
) -> mujoco.MjSpec:
    """读入 teleop.xml 并派生出 Cube Yaw 预览场景，返回未编译的 MjSpec。"""
    spec = mujoco.MjSpec.from_file(str(MODEL_DIR / MODEL_XML))
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC  # GUIDE 5.6 椭圆锥（XML 未显式设置）
    # 椭圆锥下 impratio=1 摩擦偏软，抓握会缓慢蠕滑、接触力衰减；10 与训练目标
    # 配置（GUIDE 3.3）一致，实测立方体稳定在掌部系 y≈+3mm（历史基准 2.9mm）。
    spec.option.impratio = 10.0

    # 手腕摆位（GUIDE 5.5）
    base = _body(spec, "base_link")
    base.pos = list(hand_pos)
    base.quat = list(HAND_QUAT_WXYZ)

    # 掌部碰撞盒与掌部坐标系（GUIDE 5.4 / 5.5）
    palm = base.add_body(name="palm", pos=[0.0, 0.0, 0.0])
    for name, pos, size in PALM_BOXES:
        palm.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=list(pos),
            size=list(size),
            rgba=[0.30, 0.55, 1.00, 0.35],
            contype=MASK_PALM_CONTYPE,
            conaffinity=MASK_PALM_CONAFFINITY,
            friction=list(FRICTION),
            condim=3,
            solref=list(SOLREF),
        )
    palm.add_site(
        name="palm_frame",
        size=[0.004, 0.0, 0.0],
        quat=list(PALM_FRAME_QUAT_WXYZ),
        rgba=[0.20, 1.00, 0.20, 0.60],
    )  # site 默认 type=sphere

    # 指胶囊掩码：资产为 31-2^i（同指自碰撞排除），补上物体(32)与掌部(64)位（GUIDE 5.4）
    for geom in spec.geoms:
        if geom.name.endswith("_contact_2") or geom.name.endswith("_contact_3") or geom.name.endswith("_contact_4"):
            geom.conaffinity |= CAPSULE_CONAFFINITY_EXTRA

    world = spec.worldbody
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        pos=[0.0, 0.0, 0.0],
        rgba=[0.25, 0.25, 0.28, 1.0],
        contype=MASK_FLOOR_CONTYPE,
        conaffinity=MASK_FLOOR_CONAFFINITY,
        friction=list(FRICTION),
        condim=3,
    )
    world.add_light(name="top", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                    pos=[0.0, 0.0, 1.5], dir=[0.0, 0.0, -1.0], diffuse=[0.9, 0.9, 0.9])
    world.add_light(name="fill", type=mujoco.mjtLightType.mjLIGHT_POINT,
                    pos=[0.6, -0.6, 0.5], dir=[-0.6, 0.6, -0.5], diffuse=[0.35, 0.35, 0.35])
    world.add_camera(
        name="side",
        pos=[0.45, -0.45, 0.42],
        xyaxes=[0.707, 0.707, 0.0, -0.231, 0.231, 0.945],  # 侧上方向掌心 (0,0,0.2) 看
    )

    # 立方体：freejoint，世界轴对齐（GUIDE 5.6）。必须加在 base_link 之后，
    # 保证 qpos 顺序为 20 个手关节在前、cube 自由关节在后。
    cube = world.add_body(name="cube", pos=list(cube_start))
    cube_free = cube.add_freejoint()
    cube_free.name = "cube_free"
    cube.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[cube_half_size] * 3,
        mass=cube_mass,
        rgba=[0.90, 0.35, 0.10, 1.0],
        contype=MASK_OBJECT_CONTYPE,
        conaffinity=MASK_OBJECT_CONAFFINITY,
        friction=list(FRICTION),
        condim=3,
        solref=list(SOLREF),
    )

    _add_keyframes(spec, cube_start)
    return spec


def _add_keyframes(spec: mujoco.MjSpec, cube_start: tuple[float, float, float]) -> None:
    """home / pregrasp 两个关键帧。qpos 顺序：按 spec 关节枚举序，cube 自由关节最后。"""
    # 资产自带的 home 关键帧只含 20 个手关节，不含 cube 自由关节，删除后重建
    for key in list(spec.keys):
        spec.delete(key)

    # 关节枚举序与编译一致；freejoint 占 7 个 qpos，ball 占 4，其余占 1
    addresses: dict[str, int] = {}
    adr = 0
    for joint in spec.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_FREE:
            width = 7
        elif joint.type == mujoco.mjtJoint.mjJNT_BALL:
            width = 4
        else:
            width = 1
        addresses[joint.name] = adr
        adr += width

    act_idx = {act.name: i for i, act in enumerate(spec.actuators)}

    for name, ctrl_map in (
        ("home", {}),
        ("pregrasp", PREGRASP_CTRL),
    ):
        key = spec.add_key()
        key.name = name
        qpos = [0.0] * adr
        for joint_name, value in ctrl_map.items():
            qpos[addresses[joint_name]] = value
        free_adr = addresses["cube_free"]
        qpos[free_adr:free_adr + 3] = list(cube_start)
        qpos[free_adr + 3:free_adr + 7] = [1.0, 0.0, 0.0, 0.0]  # quat(wxyz)
        key.qpos = qpos
        ctrl = [0.0] * len(spec.actuators)
        for joint_name, value in ctrl_map.items():
            ctrl[act_idx[joint_name]] = value
        key.ctrl = ctrl


def compile_scene(spec: mujoco.MjSpec) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """编译并做基本一致性断言，返回 (model, data)。"""
    model = spec.compile()
    n_hand_joints = 5 * 4
    if model.nu != n_hand_joints:
        raise ValueError(f"期望 {n_hand_joints} 个执行器，实际 {model.nu}")
    if model.nq != n_hand_joints + 7:
        raise ValueError(f"期望 nq={n_hand_joints + 7}（20 关节 + cube freejoint），实际 {model.nq}")
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free") != -1:
        cube_adr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]
        if cube_adr != n_hand_joints:
            raise ValueError(f"cube freejoint qpos 地址 {cube_adr} != {n_hand_joints}，keyframe 布局失配")
    return model, mujoco.MjData(model)
