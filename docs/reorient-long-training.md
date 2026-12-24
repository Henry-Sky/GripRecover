# Reorient 长时间强化训练

依据用户最新要求，仅推进 Reorient 普通 PPO，Rotate 与世界模型辅助组暂缓。配置 `configs/training/pod_reorient_long.yaml`。保留上一轮所有结果，另存 `outputs/reorient90_adaptive_v2/`，继续使用 Pod 项目内依赖和 tmux 守护。

每次尝试追加 50,331,648 个全局环境步，128 个独立 CPU 采样进程。每环境 rollout 512 步（10.24 秒），全局 rollout 65,536 步，共 768 轮优化。batch 512、每轮 5 epoch、学习率 1e-4。每 1,048,576 步保存 checkpoint，并以开发种子 0 做确定性完整回合评价；最终使用 21000–21009 原评价种子。开发种子不可当成独立测试证据。

迁移上一轮 `outputs/pod_parallel/reorient_ppo/attempt_1` 的 actor、critic 和观察归一化统计；改用 gSDE，重新初始化噪声参数和优化器，新的步数从 0 计数。这属于权重热启动，不是原优化过程的精确续跑。中断后的本轮 checkpoint 则使用原有严格恢复入口，继承本轮优化器和步数。

探索采用已有 SB3 的 `use_sde=true`，每 32 个控制步（0.64 秒）重新采样探索噪声矩阵，使扰动具有时间相关性。`log_std_init=-3` 是潜在特征噪声矩阵参数，不等于旧策略每关节标准差，也不代表确定性回放的运动幅度。此项按当前锁定 SB3 实测；API 说明见 [PPO 文档](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)。不修改 20 维关节目标、物理限位、控制频率或执行动作映射。

gamma 从 0.99 改为 0.999（50 Hz 下折扣时域约从 2 秒变为 20 秒），GAE lambda 从 0.95 改为 0.98，ent_coef=0.001。按最新要求改为±90°目标（独立配置 `configs/tasks/reorient90.yaml`），增加距离自适应奖励，保持 3°内连续稳定 1 秒门槛；没有使用示范、课程、额外物体力或事后动作倍增。预算用完不等于成功，不承诺达标。

历史奖励每步为：`10*(上一误差-当前误差) - 当前误差 + 稳定指示 - 0.01*平均动作差平方 - 5*失败指示 + 5*成功指示`。误差单位弧度，50 Hz。稳定还要求位置误差≤2厘米、线速度≤0.02米/秒、角速度≤0.3弧度/秒、至少两指接触。8秒超时。

旧结果失败证据：全部评价失败为超时，训练确实更新权重；普通 PPO 平均最终误差13.99°，辅助组17.64°，未达到3°；随机训练中短暂出现约2°但最长连续稳定仅0.02秒。普通 PPO 在评价种子21000的关节平均运动范围约3.7°，主要为抓取姿态附近微调。负方向目标有所改善，正方向的两个评价目标仍无改善，方向条件下的动作尚未充分学成。探索不连贯和长时序信用分配是改进假设，本轮不能预先声称已证实其因果作用。

守护规则：单次尝试最多12小时，整个队列最多24小时，额外重试最多一次；心跳/启动600秒超时。代码变化、停止请求或数值异常按原守护规则处理。仅运行一个采样池，不启动全局系统服务。

Pod 中启停：

```bash
cd /workspace/GripRecover
export UV_PYTHON_INSTALL_DIR=/workspace/GripRecover/.tools/python
export UV_PYTHON_BIN_DIR=/workspace/GripRecover/.tools/bin
.tools/bin/uv run --locked --offline --extra rl python scripts/pod_guard.py start \
  --plan configs/training/pod_reorient_long.yaml --output outputs/reorient90_adaptive_v2 --session griprecover-reorient90
.tools/bin/uv run --locked --offline --extra rl python scripts/pod_guard.py status --output outputs/reorient90_adaptive_v2
.tools/bin/uv run --locked --offline --extra rl python scripts/pod_guard.py stop --output outputs/reorient90_adaptive_v2
```

新预览默认以青色线框显示目标姿态，只有一个物理方块。T 显示/隐藏目标；`--goal-style hidden` 可直接隐藏，`solid` 可保留原半透明显示。G 重置回合。模型训练效果以评价为准，预览不人为放大输出。

90°是新的任务设置，原15–25°成功率不可直接作为同任务比较。热启动仅允许目标角度范围变化，仍严格验证其余物理、观察、动作和资产契约；正式续训 checkpoint 必须与新任务完整契约一致。

最新奖励：误差≥25°时进度权重50、动作变化惩罚0.001，额外奖励每步朝目标的有符号角速度（以1rad/s封顶）；误差≤5°时进度权重10、动作变化惩罚0.1，并惩罚角速度平方，中间平滑过渡。稳定奖励2/步，成功奖励20；只允许奖励和目标范围做显式热启动变更，其他契约保持严格验证。新任务不是旧奖励的公平对比消融。

为防止远目标累计负奖励诱导提前掉落，90°任务误差权重降为0.1，掉落惩罚增至200。即便静止误差达到180°，8秒400步未折扣误差扣分上限约125.7，仍低于一次掉落惩罚；这仅排除这一项诱因，不是防止所有奖励投机的证明。
