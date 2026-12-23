# Pod 128 路开发训练结果

六组作业全部完成，每组 1,048,576 条真实环境转移，总计 6,291,456 条。全队列（吞吐测试、训练、保存与评价）耗时 27.94 分钟，每组一次尝试，无自动重试。实验源码为 `1e38117d1ea83d3952873322fbc133bf42d568cb`，运行时工作树干净。

128 个独立 MuJoCo CPU 采样进程，主进程 CPU PPO；每环境 rollout 128 步，组成 16,384 步全局 rollout，共 64 轮，每轮 5 epoch、batch 512。每作业 Adam 更新 10,240 次。训练种子 17；评价种子 21000–21009。辅助组冻结阶段一世界模型，仅添加预测特征。此轮仍为单训练种子开发实验。

| 任务 | 方法 | 成功/尝试 | 平均最终姿态误差 | 平均有符号净转角 | 训练用时 |
| --- | --- | --- | --- | --- | --- |
| reorient | ppo | 0/10 | 13.99° | — | 207.8 秒 |
| reorient | wm_ppo | 0/10 | 17.64° | — | 224.2 秒 |
| rotate | ppo | 0/10 | 6.91° | 3.57° | 194.4 秒 |
| rotate | wm_ppo | 0/10 | 5.21° | -0.35° | 202.8 秒 |
| hold | ppo | 10/10 | 6.14° | — | 220.8 秒 |
| hold | wm_ppo | 10/10 | 6.96° | — | 233.7 秒 |

固定控制 Hold 同样为 10/10；Reorient、Rotate 固定控制均为 0/10。四个调姿/旋转学习组的评价失败全部为 time_limit，没有掉落或初始化失败；评价无 MuJoCo 数值警告。Rotate 的成功指标是展开后的有符号净转角及末段受控旋转，最终四元数误差不能代替 360° 进度。

## 失败证据与解释

Reorient 有局部改善：固定控制平均最终误差 18.27°，普通 PPO 降至 13.99°，辅助组 17.64°，均达不到 3° 内连续稳定 1 秒的成功门槛。两训练组最小误差分别约 2.04°/2.06°，但满足全部稳定条件的最长连续时间均仅 0.02 秒；最小误差与最长稳定可能来自不同回合。训练中的 2,560 个完成回合均无成功。

Rotate 普通/辅助 PPO 平均有符号净转角仅 3.57°/−0.35°，距离要求的 360° 很远；两组训练最长受控旋转均仅 0.06 秒，而要求 1 秒。每组 1,024 个完成训练回合均无成功。完整一圈的物理可达性尚无成功控制轨迹证据；已有角度展开数学测试不等于物理手能转完一圈。

当前策略从抓取姿态初始化，20 维绝对位置命令以 50 Hz 逐步采样高斯动作，训练结束的平均标准差仍约 0.12。这种探索能产生很多局部扰动，但难以自然形成先松指、协同转动、再接触的连续动作；这属于待针对性诊断的解释，不是本轮通过消融证明的因果结论。128 路增加吞吐，并没有自动增加动作的时间相关性。

gamma=0.99 在 50 Hz 下每约 2 秒折扣到 e 的负一次方；达到 0.5 rad/s 目标转速时，转一圈约需 12.6 秒，远期终点成功奖励会被强烈折扣。稠密进度奖励仍存在，因此不能据此断言 PPO 无法学习；应诊断时域、探索和奖励权衡，而不是只追加同配置步数。

冻结的世界模型来自阶段一 9,800 条转移，数据不含完成调姿/整圈旋转的成功回合；策略收到的是固定参考抓取动作下的 13 维预测特征，没有候选动作在线规划或想象轨迹训练。本轮没有观察到成功率收益，单训练种子也不足以判定方法优劣。

建议后续先跑通已验证可达的 Reorient 单目标，分别诊断低频/时间相关探索、稳定保持和目标方向；在开发集做课程训练，原评价的 3°/1 秒门槛保持不变。Rotate 先用可解释控制验证 10°→30°→90° 等局部旋转及重新接触，再验证完整一圈，随后扩大 PPO；不直接把同配置预算提高十倍。

## 下载与 Mac 回放

完整服务器目录已下载至 `outputs/pod_parallel/`；逐文件核对 1315 个文件、65,286,544 字节，SHA-256 全部一致。模型目录包含结构/权重 `model.zip`、观察归一化 `vecnormalize.pkl`、接口 `manifest.json`、训练/评价记录及周期 checkpoint；辅助组自带 `worldmodel/`。不复制 Linux 虚拟环境。

六个模型均已在 Mac 使用种子 21000 完成一个完整确定性回合及匹配固定控制，成功/超时与 Pod 一致，无数值警告；最终姿态误差的跨端差异小于 8e-7 rad。此项是无界面回放，尚未以人工观察确认本轮 GUI 与键盘交互。结果见 `outputs/pod_parallel_mac_replay/summary.json`。

在 Mac 项目根目录执行以下命令（PPO 自动控制，G 重置同一种子；回合结束后暂停）：

```bash
cd /Users/henry/Documents/AAA-Projects/GripRecover
uv run --locked --extra rl mjpython scripts/preview.py --task hold \
  --checkpoint outputs/pod_parallel/hold_ppo/attempt_1 --seed 21000
uv run --locked --extra rl mjpython scripts/preview.py --task reorient \
  --checkpoint outputs/pod_parallel/reorient_ppo/attempt_1 --seed 21000
uv run --locked --extra rl mjpython scripts/preview.py --task rotate \
  --checkpoint outputs/pod_parallel/rotate_ppo/attempt_1 --seed 21000
```

预览预测特征辅助组，将路径中的 `hold_ppo` / `reorient_ppo` / `rotate_ppo` 分别换为 `hold_wm_ppo` / `reorient_wm_ppo` / `rotate_wm_ppo`。所有路径指向本轮最终模型；Reorient/Rotate 的模型可回放，但未通过任务成功门槛。
