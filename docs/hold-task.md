# 立方体接触与最小 Hold 环境

日期：2026-12-22。范围：补充 P1 的立方体交互与可重复初始抓取，实现 P2a 的最小 CPU Hold 任务。当前结果为工程验证，未训练 PPO、世界模型或恢复策略，P1/P2 全部验收尚未完成。

本文保留首次立方体基线及当时的 38 项测试记录。后续已扩展多物体、配置 v2 和 48 项测试，现行配置结构与对照方法见 [多物体 Hold 说明](hold-objects.md)。

## 场景与重置

- 使用已固定版本的原版 Wuji 右手，掌部位置 `[0, 0, 0.2] m`；绕世界 Y 轴旋转 -90°，将掌部局部 +X 转到世界 +Z，使掌心向上。
- 物体为边长 50 mm、质量 50 g 的刚性立方体。它始终使用自由关节，没有焊接、固定支撑或物体执行器。
- 初始位置在掌部坐标系为 `[0.045, 0, 0.08] m`，各轴独立加入 ±0.5 mm 均匀噪声，通过 `reset(seed=...)` 复现。
- 从开手姿态用 0.5 秒线性增加关节目标，持续真实重力/接触步进至 3 秒，获得初始抓取；这段准备时间单独记录，不计入 Hold 成功窗口。
- 重置初始穿透超过配置容差时拒绝该 reset；准备后掉落也报错，不静默重采样。准备期间与正式任务期间均未施加额外物体支撑力。
- Hold 目标位姿取准备结束时的物体位姿；正式回合只保持关节目标，不重写物体位置。更复杂姿态调整将在后续 Reorient 实现。

配置见 `configs/tasks/hold.yaml`，任务实现见 `src/griprecover/envs/hold.py`。通过场景配置回调复用 `WujiHand` 的控制映射，保留原版裸手预览与测试。

## 接口与观察

实现 [Gymnasium 环境接口](https://gymnasium.farama.org/api/env/)：

```python
from griprecover.envs.hold import HoldEnv

env = HoldEnv()
obs, info = env.reset(seed=0)
while True:
    obs, reward, terminated, truncated, info = env.step(env.reference_action)
    if terminated or truncated:
        break
env.close()
```

动作沿用 20 维归一化绝对关节位置目标，控制频率 50 Hz，物理频率 500 Hz。超限动作截断到有效范围，非法维度及非有限值拒绝。对象加入后 `nq=27`、`nv=26`、`nu=20`，手部状态仍通过明确关节索引读取。

| 观察键 | 形状 | 定义 |
| --- | --- | --- |
| `state` | 53 | 20 个关节位置、20 个速度、物体相对位置 3、四元数 4、线速度 3、角速度 3 |
| `target_pose` | 7 | 掌部坐标系中的目标位置和四元数 |
| `contact_mask` | 6 | finger1–finger5、palm，是否有超过阈值的有效物体接触 |
| `normal_force` | 6 | 各区域接触法向力标量之和，单位 N |
| `contact_position` | 6 × 3 | 掌部坐标系下法向力加权的接触位置；无效区域为 0，并结合 mask 使用 |

位置与速度使用固定掌部坐标系，四元数使用 `wxyz`；姿态误差为 SO(3) 最短角距离，处理四元数正负号等价性。上述物体状态和接触数据均为仿真真值，不代表现有真实传感器能力。

接触读取实现于 `src/griprecover/contacts/features.py`：逐个检查物体接触，并调用 [MuJoCo 接触力接口](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-contactforce)，只累计有效约束且法向力至少 0.01 N 的接触；切向力模长、接触数量、地面接触和最小接触距离放在 `info`。手指自接触不计入物体接触，地面接触单独记录。

物体的碰撞掩码覆盖上游两种物理碰撞组；视觉网格仍不参与碰撞。手部原有碰撞参数未被改成简单可视网格替代品。六个候选区域始终存在，不因当下接触数量改变观察维度。

## 成功、失败与超时

以下为可配置的调试门槛，尚未冻结为研究基准：

| 条件 | 当前设置 |
| --- | --- |
| 位置偏移 | 相对重置后目标不超过 20 mm |
| 姿态偏移 | 不超过 0.35 rad |
| 线速度 / 角速度 | 不超过 0.02 m/s / 0.3 rad/s |
| 接触 | 至少两根手指有效接触，不能靠地面支撑 |
| 成功 | 上述条件连续满足 3 秒，`terminated=True`、`is_success=True` |
| 失败 | 物体低于世界高度 0.1 m、离掌部原点超过 0.15 m，或有效接触地面；`terminated=True` |
| 超时 | 未成功也未失败，回合达到 8 秒；`truncated=True` |

奖励包括稳定保持收益、位置/姿态误差、动作变化代价和失败惩罚，没有将接触数量或接触力最大化作为目标。完成回合后必须 reset；可由 `info` 区分失败、成功和时间限制。

## 实测结果

- 安装项目内 `gymnasium==1.4.0`，未修改全局工具；锁定离线同步通过。
- `38 passed`：新增自由物体/坐标契约、相同种子重置复现、Hold 完整回合、掉落失败、时间截断、地面接触排除及四元数符号验证；原有手部测试继续通过。
- Gymnasium `check_env` 通过；因部分状态和力的 Box 范围使用无穷边界，检查器给出范围建议警告，未出现 API 或确定性错误。MuJoCo 数值警告计数为 0。
- 固定种子 0–9，每个回合准备 3 秒，再使用固定抓取目标连续保持 3 秒：10/10 完成当前工程门槛。初始噪声仅为 ±0.5 mm，不能据此宣称扰动鲁棒性或恢复能力。
- 十个回合最大位置误差约 2.024 mm，最大最终姿态误差约 0.097 rad；至少两根手指有效接触，最大物体接触穿透约 0.355 mm，无 MuJoCo 警告。
- 静态渲染已生成并观察：`outputs/hold.png`。macOS 手动 Hold 预览启动并正常退出；实际拖动滑块及 G 键的屏幕交互观察尚未验收。
- 评估报告：`outputs/hold_check.json`，保存种子、配置、依赖/资产版本、控制契约、逐回合统计及首回合轨迹。本项目尚未初始化 Git，当前 `git_commit` 为 null。

本次实际执行：

```bash
uv add gymnasium
uv sync --locked --offline
uv run --locked --offline pytest -q
uv run --locked --offline python scripts/check_hold.py --episodes 10 --check-api
uv run --locked --offline python scripts/render_hand.py --task hold
uv run --locked --offline mjpython scripts/preview.py --task hold --seconds 2
uv run --locked --offline ruff check .
uv run --locked --offline ruff format --check .
```

## 本地交互

```bash
# 默认手动：右侧 Control 滑块；按 G 重新执行准备过程，恢复初始抓取
uv run --locked mjpython scripts/preview.py --task hold

# 固定抓取目标的物理回放，会覆盖手动滑块输入
uv run --locked mjpython scripts/preview.py --task hold --static

# 无界面完整回合评估
uv run --locked python scripts/check_hold.py --episodes 10
```

预览以自由物理交互为目的，不会在 Hold 成功时自动重置；正式回合评估通过 `HoldEnv.step()` 或 `check_hold.py` 进行。裸手自动演示继续用 `--demo`，不与物体 Hold 模式混用。

后续仍需补齐圆柱/球、抓取姿态多样性、正式基准阈值、Reorient/Rotate，以及 A800 后端实测与 PPO；失稳恢复和世界模型保持后续阶段范围。
