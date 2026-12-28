"""B2_v4 Cube Yaw 场景派生检查（Mac 原生 MuJoCo 可运行，不依赖 mjlab）。

锁定 docs/GUIDE.md 第 5 节在 src/robots/b2_v4/spec.py 中的派生结果：
关节布局与限位、转轴符号、碰撞掩码、掌部碰撞盒、palm_frame 坐标系、
执行器增益、关键帧与立方体落掌物理。
"""

import mujoco
import numpy as np
import pytest

from robots.b2_v4.spec import CUBE_START, FINGERS, build_spec, compile_scene

SQ2 = float(np.sqrt(0.5))

# GUIDE 5.2 关节限位（拇指到小指、J1 到 J4）
EXPECTED_RANGES = {
    "thumb_J1_joint": (-0.875, 2.28), "thumb_J2_joint": (-0.175, 1.75),
    "thumb_J3_joint": (-0.175, 1.75), "thumb_J4_joint": (-0.628, 1.75),
    "index_J1_joint": (-0.175, 1.75), "index_J2_joint": (-0.471, 0.471),
    "index_J3_joint": (-0.175, 2.0), "index_J4_joint": (-0.628, 2.0),
    "middle_J1_joint": (-0.175, 1.75), "middle_J2_joint": (-0.471, 0.471),
    "middle_J3_joint": (-0.175, 2.0), "middle_J4_joint": (-0.628, 2.0),
    "ring_J1_joint": (-0.175, 1.75), "ring_J2_joint": (-0.471, 0.471),
    "ring_J3_joint": (-0.175, 2.0), "ring_J4_joint": (-0.628, 1.75),
    "little_J1_joint": (-0.175, 1.75), "little_J2_joint": (-0.471, 0.471),
    "little_J3_joint": (-0.175, 2.0), "little_J4_joint": (-0.628, 2.0),
}

# GUIDE 5.4 掌部碰撞盒：base_link 局部 pos / 半尺寸 (m)
EXPECTED_PALM_BOXES = {
    "palm_collision_main": ((0.0, 0.0, 0.0085), (0.044, 0.018, 0.0335)),
    "palm_collision_root": ((0.0, -0.003, -0.0335), (0.044, 0.015, 0.0085)),
}


@pytest.fixture(scope="module")
def model():
    spec = build_spec()
    compiled, _ = compile_scene(spec)
    return compiled


def _geom(model, name):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0, f"geom '{name}' 不存在"
    return gid


def test_joint_layout(model):
    """20 DoF：5 指 × J1–J4 hinge；唯一 freejoint 属于 cube；base_link 固定。"""
    hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    frees = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    assert len(hinges) == 20 and len(frees) == 1 and model.njnt == 21
    assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, frees[0]) == "cube_free"
    assert model.jnt_bodyid[frees[0]] == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    assert not any(model.jnt_bodyid[j] == base for j in range(model.njnt))
    for finger in FINGERS:
        names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in hinges}
        assert sum(1 for n in names if n.startswith(finger)) == 4
    assert (model.nq, model.nv, model.nu) == (27, 26, 20)


def test_joint_ranges_match_guide(model):
    for name, expected in EXPECTED_RANGES.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert jid >= 0, f"关节 '{name}' 不存在"
        np.testing.assert_allclose(model.jnt_range[jid], expected, atol=1e-9)


def test_joint_axes_and_little_j1_sign(model):
    """所有铰链局部转轴 (0,0,1)，仅 little J1 为 (0,0,-1)（GUIDE 5.2）。"""
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        expected = (0.0, 0.0, -1.0) if name == "little_J1_joint" else (0.0, 0.0, 1.0)
        np.testing.assert_allclose(model.jnt_axis[j], expected, atol=1e-12)


def test_collision_masks(model):
    """掌盒 64/63、物体 32/223、地面 128/32、指胶囊 contype=2^i 且 conaffinity=127-2^i。"""
    for name, (contype, conaffinity) in {
        "palm_collision_main": (64, 63),
        "palm_collision_root": (64, 63),
        "cube_geom": (32, 223),
        "floor": (128, 32),
    }.items():
        gid = _geom(model, name)
        assert model.geom_contype[gid] == contype, name
        assert model.geom_conaffinity[gid] == conaffinity, name
    for i, finger in enumerate(FINGERS):
        for suffix in ("_contact_2", "_contact_3", "_contact_4"):
            gid = _geom(model, f"{finger}{suffix}")
            assert model.geom_contype[gid] == 2 ** i, f"{finger}{suffix}"
            assert model.geom_conaffinity[gid] == 127 - 2 ** i, f"{finger}{suffix}"


def test_palm_collision_boxes(model):
    palm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "palm")
    assert palm >= 0
    for name, (pos, size) in EXPECTED_PALM_BOXES.items():
        gid = _geom(model, name)
        assert model.geom_bodyid[gid] == palm
        assert model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX
        np.testing.assert_allclose(model.geom_pos[gid], pos, atol=1e-12)
        np.testing.assert_allclose(model.geom_size[gid], size, atol=1e-12)


def test_palm_frame_site_world_aligned(model):
    """palm_frame 在 palm body 原点，局部四元数补偿 base_link 旋转后与世界轴对齐。"""
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "palm_frame")
    assert sid >= 0
    palm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "palm")
    assert model.site_bodyid[sid] == palm
    np.testing.assert_allclose(model.site_pos[sid], [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(model.site_quat[sid], [0.0, 0.0, SQ2, SQ2], atol=1e-9)
    # 世界对齐数值验证：mj_forward 后 site 的 xmat 接近单位阵
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.site_xmat[sid].reshape(3, 3), np.eye(3), atol=1e-6)


def test_actuator_gains_preserved(model):
    """资产执行器 kp=0.35, kv=0.012, forcerange ±0.5（GUIDE 5.3；mjlab 接入前原样保留）。"""
    for a in range(model.nu):
        assert model.actuator_gainprm[a, 0] == pytest.approx(0.35)
        assert model.actuator_biasprm[a, 2] == pytest.approx(-0.012)  # biastype=affine, -kv
        np.testing.assert_allclose(model.actuator_forcerange[a], [-0.5, 0.5])


def test_positive_j1_curls_all_fingers(model):
    """回归锁定：小指 J1 数值符号与其他指一致（轴反向已被 body euler 补偿）。

    正角度 J1 使指尖向上卷过掌心（z 上升）；负角度在 -0.175 限位被削。
    动作空间按同号处理，不能再按局部轴向量猜符号。
    """
    data = mujoco.MjData(model)
    for finger in ("index", "middle", "ring", "little"):
        mujoco.mj_resetDataKeyframe(model, data, 0)  # home
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{finger}_J1_joint")
        data.ctrl[:] = 0.0
        data.ctrl[aid] = 0.5
        for _ in range(1500):
            mujoco.mj_step(model, data)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{finger}_J4")
        assert data.xpos[bid][2] > 0.22, f"{finger} 正角度 J1 未向上卷（z={data.xpos[bid][2]:.3f}）"


def test_keyframes(model):
    assert model.nkey == 2
    names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, k) for k in range(model.nkey)}
    assert names == {"home", "pregrasp"}
    for k in range(model.nkey):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, k) == "home":
            np.testing.assert_allclose(model.key_qpos[k][:20], 0.0, atol=1e-12)
            np.testing.assert_allclose(model.key_qpos[k][-7:-4], CUBE_START, atol=1e-12)
            np.testing.assert_allclose(model.key_qpos[k][-4:], [1.0, 0.0, 0.0, 0.0], atol=1e-12)
            np.testing.assert_allclose(model.key_ctrl[k], 0.0, atol=1e-12)


def test_cube_settles_on_palm(model):
    """home 姿态沉降 1 s：立方体停在掌部碰撞盒上，接触力合计 ≈ 重力。"""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    for _ in range(1000):
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all()
    cube_id = _geom(model, "cube_geom")
    _geom(model, "palm_collision_main")  # 顺带确认掌盒存在
    pair_names = set()
    total_force = 0.0
    for i in range(data.ncon):
        con = data.contact[i]
        if cube_id not in (con.geom1, con.geom2):
            continue
        other = con.geom2 if con.geom1 == cube_id else con.geom1
        pair_names.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other))
        frame = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, frame)
        total_force += float(np.linalg.norm(frame))
    assert "palm_collision_main" in pair_names
    assert "floor" not in pair_names, "立方体穿透掌盒掉到地面"
    # 掌盒顶 0.218 m + 半边长 0.025 m
    assert data.qpos[-5] == pytest.approx(0.243, abs=2e-3)
    assert total_force == pytest.approx(0.035 * 9.81, abs=0.05)
