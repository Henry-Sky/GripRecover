# 长训练内存监控

当前90°训练固定在提交 `78a26a7`，不为安装监控而更新运行中的源码或重启训练。独立脚本 `scripts/watch_training_memory.py` 复制到 Pod `outputs/runtime_tools/watch_training_memory.py`，部署文件哈希记录在 `outputs/reorient90_adaptive_v2/memory-monitor-deployment.json`。Mac/GitHub 保留监控源代码；Pod 的训练版本继续固定，待本轮退出后再统一更新主分支。

首轮快照：131个进程合计RSS约39.30 GiB，主进程约471 MiB；128个采样进程占绝大多数。RSS相加包含共享页的重复计算，是保守占用上界，不应将39 GiB本身认定为泄漏。Pod cgroup v1 内存限额约为2^63字节，当前没有实际容器内存硬限额；仍按项目限制保护。

后台会话 `griprecover-memory` 每30秒读取训练守护记录的进程身份，核验启动时间、进程组、会话、UID和项目工作目录后统计内存。不会扫描或终止其他项目作业。

- 进程组合计RSS超过64 GiB，或训练主进程RSS超过4 GiB，或节点可用内存低于8 GiB；连续两次触发后写入本训练的 `stop.request`。
- 原训练守护收到请求后清理所属进程组；保留最近已经完成的checkpoint。监控不会声称保存了触发时刻的模型，不自动无限重启。
- 约10–15分钟窗口内RSS增加超过2 GiB时设置 `trend_alert`，提示增长趋势；仅趋势告警不强制停止。单次快照不能排除泄漏。
- `memory-status.json` 原子更新当前状态，`memory-history.jsonl` 保存采样历史，单文件10 MiB轮转并只保留一个旧文件；趋势历史使用定长队列，项目级锁防止重复监控。
- 训练结束或停止后监控退出。可以单独查看 `memory-monitor.log`；空日志不代表没有采样，以 `memory-status.json` 的时间为准。

启动方式（Pod内，不需要改系统服务）：

```bash
cd /workspace/GripRecover
.venv/bin/python outputs/runtime_tools/watch_training_memory.py \
  --run-dir outputs/reorient90_adaptive_v2 --repository /workspace/GripRecover
```

正式实例已通过tmux后台启动，不能在同一个目录重复启动。通过独立测试进程验证：连续两次实际超低内存阈值触发停止文件，监控程序本身不会直接杀死被测进程。Mac阈值测试通过，Linux实际停止请求测试通过。

代码检查：PPO rollout缓存有固定大小；训练回合摘要列表会随回合数增长，这是已知的有意保留日志，并非已证实的泄漏。当前运行不做热替换；其潜在增长由主进程4 GiB阈值兜底，后续可在正常训练切换时改为流式保存。当前部署不保证MuJoCo或PyTorch绝无泄漏，需依据连续采样判断。
