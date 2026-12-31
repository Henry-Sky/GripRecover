"""Resettable native MuJoCo playback state; independent of the viewer and torch."""

from __future__ import annotations

import mujoco
import numpy as np


class NativePlayback:
    def __init__(
        self,
        model,
        data,
        cache,
        actor,
        *,
        fingers,
        control_period=0.05,
        minimum_height=0.14,
        max_position_error=0.08,
    ):
        self.model, self.data, self.cache, self.actor = model, data, cache, actor
        self.control_period = control_period
        self.minimum_height = minimum_height
        self.max_position_error = max_position_error
        self.substeps = round(control_period / model.opt.timestep)
        if self.substeps < 1 or not np.isclose(self.substeps * model.opt.timestep, control_period):
            raise ValueError("Control period must be an integer number of physics steps")
        names = [f"{finger}_J{joint}_joint" for finger in fingers for joint in range(1, 5)]
        self.joints = np.array([model.joint(name).id for name in names])
        self.qadr = model.jnt_qposadr[self.joints]
        self.vadr = model.jnt_dofadr[self.joints]
        self.actuators = np.array([model.actuator(name).id for name in names])
        self.cube_joint = model.joint("cube_free").id
        self.cube_qadr = int(model.jnt_qposadr[self.cube_joint])
        self.cube_vadr = int(model.jnt_dofadr[self.cube_joint])
        self.palm_site = model.site("palm_frame").id
        self.lower, self.upper = model.jnt_range[self.joints].T
        self.reset()

    def reset(self):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = self.cache["joint_pos"][0]
        d.qvel[self.vadr] = self.cache["joint_vel"][0]
        self.target = np.clip(self.cache["cmd_targets"][0].copy(), self.lower, self.upper)
        d.ctrl[self.actuators] = self.target
        mujoco.mj_forward(m, d)
        pose = self.cache["cube_pose_rel"][0]
        rotation = d.site_xmat[self.palm_site].reshape(3, 3)
        d.qpos[self.cube_qadr : self.cube_qadr + 3] = (
            d.site_xpos[self.palm_site] + rotation @ pose[:3]
        )
        palm_quat = np.empty(4)
        mujoco.mju_mat2Quat(palm_quat, rotation.ravel())
        mujoco.mju_mulQuat(d.qpos[self.cube_qadr + 3 : self.cube_qadr + 7], palm_quat, pose[3:])
        for key, offset in [("cube_lin_vel", 0), ("cube_ang_vel", 3)]:
            if key in self.cache:
                d.qvel[self.cube_vadr + offset : self.cube_vadr + offset + 3] = self.cache[key][0]
        mujoco.mj_forward(m, d)
        self.reference_position = d.qpos[self.cube_qadr : self.cube_qadr + 3].copy()
        self.joint_history = np.tile(d.qpos[self.qadr], (10, 1))
        self.command_history = np.tile(self.target, (10, 1))
        self.steps = 0

    def adopt_manual_target(self):
        self.target = np.clip(self.data.ctrl[self.actuators].copy(), self.lower, self.upper)
        self.data.ctrl[self.actuators] = self.target
        self.command_history[-1] = self.target
        self.joint_history[-1] = self.data.qpos[self.qadr]

    def step(self, *, policy_enabled=True):
        previous = self.target.copy()
        if policy_enabled:
            obs = np.concatenate([self.joint_history.ravel(), self.command_history.ravel()])
            action = np.clip(self.actor(obs), -1, 1)
            self.target = np.clip(previous + action / 24, self.lower, self.upper)
        else:
            self.adopt_manual_target()
        for index in range(self.substeps):
            self.data.ctrl[self.actuators] = (
                previous + (self.target - previous) * (index + 1) / self.substeps
            )
            mujoco.mj_step(self.model, self.data)
        self.joint_history[:-1] = self.joint_history[1:].copy()
        self.joint_history[-1] = self.data.qpos[self.qadr]
        self.command_history[:-1] = self.command_history[1:].copy()
        self.command_history[-1] = self.target
        self.steps += 1

    def failure_reason(self):
        if not np.isfinite(self.data.qpos).all():
            return "状态异常"
        position = self.data.qpos[self.cube_qadr : self.cube_qadr + 3]
        if position[2] < self.minimum_height:
            return "物块掉落"
        if np.linalg.norm(position - self.reference_position) > self.max_position_error:
            return "物块位置越界"
        return None


def capture_state(model, data, fingers):
    """把当前全状态转成 grasp-cache 预览 JSON 的 preview_state 字典。

    键与 reset() 的读取约定一致：cube_pose_rel 为 palm 系（位置 + wxyz 四元数），
    cube_lin_vel / cube_ang_vel 为世界系，四元数顺序 wxyz。
    """
    joint_names = [f"{finger}_J{joint}_joint" for finger in fingers for joint in range(1, 5)]
    joints = np.array([model.joint(name).id for name in joint_names])
    qadr = model.jnt_qposadr[joints]
    vadr = model.jnt_dofadr[joints]
    actuators = np.array([model.actuator(name).id for name in joint_names])
    cube_joint = model.joint("cube_free").id
    cube_qadr = int(model.jnt_qposadr[cube_joint])
    cube_bid = int(model.jnt_bodyid[cube_joint])
    palm = model.site("palm_frame").id
    rotation = data.site_xmat[palm].reshape(3, 3)
    palm_pos = data.site_xpos[palm]
    palm_quat = np.empty(4)
    mujoco.mju_mat2Quat(palm_quat, rotation.ravel())
    cube_pos = data.qpos[cube_qadr : cube_qadr + 3]
    cube_quat = data.qpos[cube_qadr + 3 : cube_qadr + 7].copy()
    conj = palm_quat * np.array([1.0, -1.0, -1.0, -1.0])
    rel_quat = np.empty(4)
    mujoco.mju_mulQuat(rel_quat, conj, cube_quat)
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, cube_bid, vel, 0)
    return {
        "joint_pos": data.qpos[qadr][None, :].copy(),
        "joint_vel": data.qvel[vadr][None, :].copy(),
        "cmd_targets": data.ctrl[actuators][None, :].copy(),
        "cube_pose_rel": np.concatenate([rotation.T @ (cube_pos - palm_pos), rel_quat])[None, :],
        "cube_lin_vel": vel[3:][None, :].copy(),
        "cube_ang_vel": vel[0:3][None, :].copy(),
    }
