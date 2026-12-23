# Pod 并行训练与后台守护

本轮已完成，实际结果、下载校验及 Mac 预览命令见 [128 路训练报告](reports/pod-parallel-comparison.md)。

本轮将三个任务的普通 PPO 与预测特征辅助 PPO 全部放到 `/workspace/GripRecover`，按 Reorient → Rotate → Hold 顺序串行执行六个作业。Mac 负责开发和回放。配置见 `configs/training/pod_background.yaml`；这是单训练种子 17 的开发实验，不能代替至少三个训练种子的正式对比。

每个作业预算为 **1,048,576 条全局真实环境转移**，不是每个 worker 各一百万步。PPO 每环境 rollout 为 128 步；32/64/128 环境分别组成 4096/8192/16384 条转移，再进行优化。每个采样进程限制为一个计算线程，训练主进程四线程；使用原生 MuJoCo CPU 后端和 CPU 网络。

启动时实际测试 32、64、128 个独立进程：预热 8 步，测量每环境 512 步，包含策略推理、世界模型特征、IPC 和自动 reset。选择吞吐最高的配置；若较小进程池达到最高值的 95%，优先较小池。吞吐测试不等于 PPO 全程训练速度；选择结果、启动成本和采样速度写入 `status.json`。同一时刻只运行一个进程池。

辅助组冻结阶段一 `outputs/phase_one_pod/worldmodel`，保持在线步数、奖励、动作约束和评价初态一致；它仍属于预测特征诊断组。额外世界模型数据/训练成本见阶段一报告，本轮不重训世界模型，也未增加扰动或恢复任务。每作业在种子 21000–21009 上评价固定控制和确定性 PPO。

## 守护与恢复

- `tmux` 会话 `griprecover-training` 内运行监督器；断开 Mac 或 `kubectl exec` 不影响作业。监督器允许守护程序崩溃后重启两次。
- 项目级文件锁防止多个守护队列同时启动；检查 Git commit 和干净工作树，检测到代码变化就停止。运行期间先停止任务再更新代码。
- 每 5 秒写训练心跳，守护器每 3 秒检查；600 秒无进度或启动超时则停止当前进程组。单次尝试上限 1 小时，整个队列上限 6 小时；恢复时不重置队列总时限。
- 每 131,072 个全局步在优化完成的 rollout 边界原子保存模型、优化器、VecNormalize、接口契约与配套世界模型。只加载模型和归一化文件哈希校验通过的 checkpoint，恢复权重/优化器后开始新回合，不恢复完整模拟器或随机数状态；可能重做上次未保存的采样。
- 训练作业最多额外重试一次；非法配置、初始化失败、数值错误直接标记失败，不静默重采样。失败会停止后续队列；查明原因后用新输出目录重跑。benchmark 每个配置最多两次启动尝试，超时/失败结果保留，可从其他成功配置选择。
- 停止/超时只终止记录且核验过 Linux PID、启动时间、会话、进程组、用户和工作目录的本项目进程，包括训练主进程已退出后的残留 worker。

这是 Pod 内项目级后台进程；Pod 被删除或重建后不会自动复活。当前 `/workspace` 是容器文件系统，不能视为持久存储。跨 Pod 恢复须另行安排持久卷、产物备份和 Kubernetes 控制器。

## 启动、查看、停止

先按 [同步手册](pod-runbook.md) 推送并拉取同一 commit，确认两端工作树干净。项目内依赖已安装；复用已有 tmux，不修改系统服务、集群控制器或全局 Python。

以下命令在 Pod 内执行：

```bash
cd /workspace/GripRecover
export UV_PYTHON_INSTALL_DIR=/workspace/GripRecover/.tools/python
export UV_PYTHON_BIN_DIR=/workspace/GripRecover/.tools/bin
.tools/bin/uv run --locked --offline --extra rl python scripts/pod_guard.py start
.tools/bin/uv run --locked --offline --extra rl python scripts/pod_guard.py status
.tools/bin/uv run --locked --offline --extra rl python scripts/pod_guard.py stop
```

可从 Mac 通过 `kubectl --context 'icce-大模型-internal' -n world-model exec henry-workstation-worker-0 -c pytorch -- ...` 执行上述命令。停止是异步请求，通常 3 秒内进入终止流程，强制退出宽限为 20 秒。不要直接删除运行目录或停止其他项目的 tmux 会话。

默认产物位于 `outputs/pod_parallel/`：

| 路径 | 内容 |
| --- | --- |
| `plan.json`、`status.json` | 冻结计划、源 commit、心跳、吞吐、当前作业、尝试及结果 |
| `guardian.log`、`supervisor.json` | 守护异常和重启次数 |
| `benchmark_*.log`、`benchmark_*_attempt_*/result.json` | 吞吐测试输出 |
| `<task>_<method>/config.yaml`、`attempt_*.log` | 实际训练配置和日志 |
| `<task>_<method>/attempt_*/` | 心跳、每 worker 回合记录、checkpoint、评价和结果 |

停过的目录保留 `stop.request`；默认不会重新启动。若要在同一源版本继续，确认守护已退出后移除停止文件并再次 start；失败尝试次数和总时限仍保留。不同源码、计划或新实验使用新的 `--output` 目录。完工后拷回产物分析并生成报告，不将正在运行或仅预算用完写成策略收敛。

## 验证

实际停止测试位于 `outputs/guardian_stop_smoke/`：后台任务收到 stop 请求后在约 3.2 秒内退出，返回码 -15，记录的子进程已清理。

实际崩溃恢复测试位于 `outputs/guardian_restart_smoke/`：运行期间 SIGKILL 守护进程后，监督器第 2 次启动了新守护，旧子进程不再存活，两个 Hold 方法最终均完成。

`tests/test_parallel_guard.py` 覆盖两进程训练的全局预算、保存、优化器续训、单环境回放、坏文件拒绝、吞吐选择，以及 Linux 上停止正确进程组和清理孤儿 worker。Mac 完整回归为 74 passed、2 skipped（Linux 专用清理测试）；Pod 全量回归 76 passed。`outputs/guardian_smoke/` 的实际 tmux 小队列已完成两个 Hold 方法各 32 步训练、checkpoint 和评价。测试源码为 `db21fe9cdec5d215f223a15cd371b0f4a09c9354`；正式吞吐和训练运行状态以其输出文件为准。
