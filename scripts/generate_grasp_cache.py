"""生成 B2_v4 抓取缓存（GUIDE 5.7 协议，Mac 原生 MuJoCo 即可运行）。

固定闭合 + 有限虚拟支撑 → 落定检测 → 快照存档。每条目记录 20 维关节角/速度、
立方体相对 palm_frame 位姿与速度、命令目标、物理参数缩放和种子；输出键名
与 tasks/cube_yaw/mdp/events.py 的缓存加载器兼容（cube_size/cube_pose_rel）。

命令示例：
    uv run python scripts/generate_grasp_cache.py --count 100 --audit   # 默认种子 57000 起，生成并 30s 保持审计
    uv run python scripts/generate_grasp_cache.py --seeds 57000 --count 4
    uv run python scripts/generate_grasp_cache.py --audit --out data/grasp/b2v4_grasp.npz  # 只审计已有缓存

参数：
    --out <路径>    输出 npz（默认 data/grasp/b2v4_grasp.npz，目录不入库）
    --seeds <int>   起始种子（默认 57000）
    --count <int>   生成条数（默认 100）
    --audit         生成后按 GUIDE 5.8 做缓存保持审计（30 s/条，通过判据输出统计）
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

import numpy as np  # noqa: E402

import mujoco  # noqa: E402
from common.embodiment import default_embodiment  # noqa: E402
from hands import spec_module  # noqa: E402

# GUIDE 5.7 固定闭合目标（弧度，thumb→little J1..J4）
CLOSURE_TARGETS = np.array([
    0.6179, 0.4034, 1.6248, 1.74,        # thumb
    1.1994, -0.0414, 1.1310, 0.5731,     # index
    1.1994, -0.0083, 1.1310, 0.6231,     # middle
    1.1994, -0.0049, 1.1310, 0.6231,     # ring
    0.3, 0.0, 0.4, 0.3,                  # little
])
# 支撑时立方体中心（世界系）
CUBE_SUPPORT_POS = np.array([-0.010, -0.006, 0.24639])
PALM_ORIGIN = np.array([0.0, 0.0, 0.2])  # palm_frame 世界原点
RAMP_END = 0.8       # 支撑撤除时刻
SETTLE_FROM = 5.8    # 开始允许落定
FAIL_AT = 8.8        # 判初始化失败
STILL_LIN = 0.02     # m/s
STILL_ANG = 0.3      # rad/s
TILT_MAX = 0.35      # rad
GRASP_FORCE = 0.01   # N，每指法向接触阈值
GRASP_FINGERS = 2    # 至少接触的手指数
SETTLE_HOLD = 0.5    # s，连续满足时长
DT = 0.001

# 审计（GUIDE 5.8）
AUDIT_SECONDS = 30
AUDIT_DISPLACE = 0.020
AUDIT_QUAT = 0.35
AUDIT_STABLE_TAIL = 3.0


def quat_angle(q1: np.ndarray, q2: np.ndarray) -> float:
    return float(2.0 * np.arccos(np.clip(abs(np.dot(q1 / np.linalg.norm(q1), q2 / np.linalg.norm(q2))), 0.0, 1.0)))


def quat_tilt(q: np.ndarray) -> float:
    """roll/pitch 偏离范数（XYZ euler），q 为 wxyz。"""
    w, x, y, z = q / np.linalg.norm(q)
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    return float(np.hypot(roll, pitch))


class HandScene:
    def __init__(self, embodiment: str | None = None) -> None:
        self.spec_mod = spec_module(embodiment or default_embodiment())
        self.fingers = self.spec_mod.FINGERS
        if len(CLOSURE_TARGETS) != 4 * len(self.fingers):
            raise ValueError("闭合目标表与手的关节数不一致（每指 4 关节）")
        spec = self.spec_mod.build_spec()
        self.model, self.data = self.spec_mod.compile_scene(spec)
        self.cube_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.cube_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        self.contact_geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{f}_contact_{s}"): f
            for f in self.fingers for s in (2, 3, 4)
        }
        self.base_mass = float(self.model.body_mass[self.cube_bid])
        self.base_friction = self.model.geom_friction[self.cube_geom].copy()
        self._geom_friction_cache = {
            g: self.model.geom_friction[g].copy() for g in self.contact_geoms
        }

    def reset(self, seed: int, mass_scale: float, friction_scale: float, pos_jitter: np.ndarray) -> None:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.model.body_mass[self.cube_bid] = self.base_mass * mass_scale
        for g, base in [(self.cube_geom, self.base_friction)] + list(self._geom_friction_cache.items()):
            self.model.geom_friction[g] = base * friction_scale
        self.support_p0 = CUBE_SUPPORT_POS + pos_jitter
        self.data.qpos[-7:-4] = self.support_p0
        self.data.qpos[-4:] = (1.0, 0.0, 0.0, 0.0)
        mujoco.mj_forward(self.model, self.data)
        self.rng = rng

    def apply_support(self, on: bool) -> None:
        if not on:
            self.data.xfrc_applied[self.cube_bid] = 0.0
            return
        p = self.data.xpos[self.cube_bid]
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.cube_bid, v6, 0)
        v_lin = v6[3:]
        mass = self.model.body_mass[self.cube_bid]
        force = np.clip(20.0 * (self.support_p0 - p) - 0.3 * v_lin, -2.0, 2.0)
        force[2] += mass * 9.81  # 重力补偿
        self.data.xfrc_applied[self.cube_bid] = [*force, 0.0, 0.0, 0.0]

    def grasp_state(self) -> tuple[int, float]:
        """返回满足法向力阈值的手指数与最大单指力。"""
        fingers: dict[str, float] = {}
        frame = np.zeros(6)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if self.cube_geom not in (g1, g2):
                continue
            finger = self.contact_geoms.get(g2 if g1 == self.cube_geom else g1)
            if finger is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, frame)
            fingers[finger] = max(fingers.get(finger, 0.0), float(frame[0]))
        strong = [f for f, n in fingers.items() if n >= GRASP_FORCE]
        return len(strong), max(fingers.values(), default=0.0)

    def body_state(self) -> tuple[np.ndarray, np.ndarray]:
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.cube_bid, v6, 0)
        return v6[3:].copy(), v6[:3].copy()  # lin, ang（世界系）

    def run_seed(self, seed: int) -> dict | None:
        rng = np.random.default_rng(seed)
        self.reset(seed,
                   mass_scale=rng.uniform(0.8, 1.2),
                   friction_scale=rng.uniform(0.8, 1.2),
                   pos_jitter=rng.uniform(-0.001, 0.001, 3))
        hold_steps = 0
        n_steps = int(FAIL_AT / DT)
        settle_start = int(SETTLE_FROM / DT)
        ramp_end = int(RAMP_END / DT)
        for step in range(n_steps):
            alpha = min(step / ramp_end, 1.0) if ramp_end else 1.0
            self.data.ctrl[:] = CLOSURE_TARGETS * alpha
            self.apply_support(step < ramp_end)
            mujoco.mj_step(self.model, self.data)
            if step < settle_start:
                continue
            v_lin, v_ang = self.body_state()
            q = self.data.xquat[self.cube_bid]
            n_fingers, _ = self.grasp_state()
            ok = (np.linalg.norm(v_lin) <= STILL_LIN and np.linalg.norm(v_ang) <= STILL_ANG
                  and quat_tilt(q) <= TILT_MAX and n_fingers >= GRASP_FINGERS)
            hold_steps = hold_steps + 1 if ok else 0
            if hold_steps >= int(SETTLE_HOLD / DT):
                return self.snapshot(seed, rng)
        return None

    def snapshot(self, seed: int, rng: np.random.Generator) -> dict:
        v_lin, v_ang = self.body_state()
        pos_world = self.data.xpos[self.cube_bid].copy()
        return {
            "seed": seed,
            "joint_pos": self.data.qpos[:20].copy(),
            "joint_vel": self.data.qvel[:20].copy(),
            "cube_pos_rel": pos_world - PALM_ORIGIN,
            "cube_quat": self.data.xquat[self.cube_bid].copy(),
            "cube_lin_vel": v_lin,
            "cube_ang_vel": v_ang,
            "cmd_targets": CLOSURE_TARGETS.copy(),
            "cube_mass": float(self.model.body_mass[self.cube_bid]),
            "friction_scale": float(self.model.geom_friction[self.cube_geom][0] / self.base_friction[0]),
        }

    def audit_entry(self, entry: dict) -> tuple[bool, str]:
        self.reset(entry["seed"],
                   entry["cube_mass"] / self.base_mass,
                   entry["friction_scale"],
                   np.zeros(3))
        self.data.qpos[:20] = entry["joint_pos"]
        self.data.qpos[-7:-4] = entry["cube_pos_rel"] + PALM_ORIGIN
        self.data.qpos[-4:] = entry["cube_quat"]
        self.data.ctrl[:] = entry["cmd_targets"]
        self.apply_support(False)
        mujoco.mj_forward(self.model, self.data)
        p0, q0 = entry["cube_pos_rel"], entry["cube_quat"]
        stable_steps = 0
        n_steps = int(AUDIT_SECONDS / DT)
        for step in range(n_steps):
            mujoco.mj_step(self.model, self.data)
            p = self.data.xpos[self.cube_bid] - PALM_ORIGIN
            if np.linalg.norm(p - p0) > AUDIT_DISPLACE:
                return False, f"位移越界 {np.linalg.norm(p - p0)*1000:.1f}mm @ {step*DT:.1f}s"
            if quat_angle(self.data.xquat[self.cube_bid], q0) > AUDIT_QUAT:
                return False, "朝向越界"
            v_lin, v_ang = self.body_state()
            n_fingers, _ = self.grasp_state()
            stable = (np.linalg.norm(v_lin) <= STILL_LIN and np.linalg.norm(v_ang) <= STILL_ANG
                      and n_fingers >= GRASP_FINGERS)
            stable_steps = stable_steps + 1 if stable else 0
            if step == n_steps - 1 and stable_steps < int(AUDIT_STABLE_TAIL / DT):
                return False, "末段未连续 3s 稳定"
        return True, "pass"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--embodiment", default=default_embodiment(),
                        help="手部代号，实现位于 model/config/<代号>/")
    parser.add_argument("--out", default=None, help="输出 npz（默认 data/grasp/<代号>_grasp.npz）")
    parser.add_argument("--seeds", type=int, default=57000)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()

    scene = HandScene(args.embodiment)
    entries, failures = [], []
    for i in range(args.count):
        seed = args.seeds + i
        snap = scene.run_seed(seed)
        if snap is None:
            failures.append(seed)
            print(f"seed {seed}: 初始化失败（{FAIL_AT}s 无快照）")
        else:
            entries.append(snap)
    if not entries:
        print("没有任何条目生成，退出")
        return 1

    out = Path(args.out or REPO_ROOT / "data/grasp" / f"{args.embodiment}_grasp.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        cube_size=np.full(len(entries), 0.025, dtype=np.float32),
        cube_pose_rel=np.array([np.r_[e["cube_pos_rel"], e["cube_quat"]] for e in entries], dtype=np.float32),
        joint_pos=np.array([e["joint_pos"] for e in entries]),
        joint_vel=np.array([e["joint_vel"] for e in entries]),
        cube_lin_vel=np.array([e["cube_lin_vel"] for e in entries]),
        cube_ang_vel=np.array([e["cube_ang_vel"] for e in entries]),
        cmd_targets=np.array([e["cmd_targets"] for e in entries]),
        cube_mass=np.array([e["cube_mass"] for e in entries]),
        friction_scale=np.array([e["friction_scale"] for e in entries]),
        seeds=np.array([e["seed"] for e in entries]),
    )
    print(f"已生成 {len(entries)}/{args.count} 条（失败 {len(failures)}: {failures}）-> {out}")

    if args.audit:
        passed = 0
        reasons: dict[str, int] = {}
        for e in entries:
            ok, why = scene.audit_entry(e)
            passed += ok
            if not ok:
                reasons[why.split(" @")[0]] = reasons.get(why.split(" @")[0], 0) + 1
        rate = passed / len(entries)
        print(f"审计: {passed}/{len(entries)} 通过 ({rate:.0%})，失败原因: {reasons or '无'}")
        return 0 if rate >= 0.9 else 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
