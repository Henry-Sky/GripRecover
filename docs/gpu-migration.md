# Reorient GPU 迁移

用户已授权停止 CPU 长训练，改为 GPU 仿真与 GPU PPO。CPU 队列 `outputs/reorient90_adaptive_v2` 已停止；最近完整 checkpoint 为 `step_9437184`，哈希已核验。停止前约12万条未保存转移不视为已恢复训练量；原产物完整保留。

## 环境

GPU 配置与锁文件独立放在 `environments/gpu/`，Linux x86_64、Python3.12.13、Torch2.10.0+cu128、MuJoCo/MuJoCo-Warp4.2.0、Warp1.20.1、SB3 2.9.2。GPU Torch 版本选择依据为 Pod 原系统同版 CUDA 构建已验证支持 A800，现又在独立Python3.12环境验证 CUDA 可用。Torch2.16 CPU checkpoint 的权重/优化器加载与再导出须通过实际 smoke 验证。

新环境位于 Pod `outputs/gpu_env/.venv`，不会替换 CPU `.venv` 或系统 Python。首次网络下载超时，使用锁文件给出的 wheel URL 和 SHA-256 在 Mac 下载，核验后传输约4GiB依赖。安装时按锁定包名从本地 wheel 索引安装，再验证 locked/offline sync 与 `uv pip check`。本项目额外以 `uv pip install --no-deps -e .` 加入该环境，因此后续 sync 使用 `--inexact` 保留editable包。

```bash
cd /workspace/GripRecover
export UV_CACHE_DIR=/workspace/GripRecover/.cache/uv
export UV_PYTHON_INSTALL_DIR=/workspace/GripRecover/.tools/python
export UV_PYTHON_BIN_DIR=/workspace/GripRecover/.tools/bin
# 已将 environments/gpu/{pyproject.toml,uv.lock} 复制到 outputs/gpu_env 后：
.tools/bin/uv sync --project outputs/gpu_env --locked --inexact
.tools/bin/uv pip install --python outputs/gpu_env/.venv/bin/python --no-deps -e .
.tools/bin/uv pip check --python outputs/gpu_env/.venv/bin/python
```

普通 Mac `uv sync --locked --extra rl` 不需要 GPU 依赖。MuJoCo Warp4.2.0 声明 Apache-2.0；本项目仅记录依赖与调用，不提交其包源码。公开 API 见 [MuJoCo Warp 文档](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html)。

## GPU 实现与保留语义

`WarpReorientBatch` 使用 CUDA graph 批量执行10个物理子步、forward与接触力读取；观察、接触聚合和奖励在CUDA tensor中计算。60维输入、20维绝对关节目标、50Hz、±90°目标、3°/1秒成功条件及8秒超时保持一致。奖励通过同一份 `reorient_reward_values` 计算，CPU包装返回标量，GPU返回tensor。手/物体资产和关节映射保持原版本。

初始化先从原 CPU 合法 reset 生成2048条训练状态，种子40000–42047；每条均验证成功，不静默丢弃失败。GPU reset随机抽取库中一条，恢复qpos/qvel/qacc_warmstart/ctrl并重新forward，保留实际库索引与种子。**这是显式的有限初始化库采样变化，不等于原来的无限连续随机抽样。** 独立评价使用另行指定种子，不使用该库。若将来扩大物体/物理随机化，须重新设计该协议；当前仅支持 nominal Reorient。

GPU训练直接使用SB3策略网络及优化器，rollout、归一化和GAE保留在CUDA；裁剪PPO目标已用单次更新与SB3实现对照。超时使用终止观察bootstrap，真实失败/成功不bootstrap。继承权重、Adam和观察统计，重建仿真回合与随机数流；MuJoCo Warp为float32，不能称为CPU模拟器状态的逐位续跑。

预设512环境、每环境512步、全局rollout262144、minibatch2048（原512），因此是新后端训练段，不是逐更新等价续跑。全局预算仍为50,331,648，恢复的9,437,184计入预算。正式批大小以实际通过的配置及输出为准，不在测试前承诺加速倍数。

每百万全局步原子保存便携bundle；CPU开发评价异步运行，最多一个进行中、一个最新待评价，防止无限堆积进程。回合摘要流式写JSONL，避免常驻Python列表增长。最终CPU评价仍保留21000–21009十个种子。checkpoint仍可通过Mac `FrozenPPOPolicy` 加载，须实测导出后回放。

## 执行前验证

1. GPU与CPU从相同4个初态、相同动作运行短轨迹；检查关节、物体位姿、接触指、终止/截断，以及单环境reset不改其他世界。预设容差：关节0.02rad、物体位置1mm、姿态2°；报告实际误差，不要求不同求解器逐位相等。
2. 实测128/512环境的GPU物理、观察和奖励吞吐；该数字不等于包含PPO优化的端到端速度。
3. 单独小预算GPU PPO smoke：确认Adam确实更新，权重/归一化/优化器可保存恢复，GPU产物回Mac可完成回合。
4. 以上通过后才生成验证报告，启动后台守护。报告保存源码文件hash与验证过的批大小，源文件变化后禁止沿用旧报告。

已完成的前置：独立GPU CUDA查询、同手模型GPU物理步进、奖励/归一化/GAE/一次PPO更新与SB3参考对照均通过。Mac完整回归曾为82 passed、3 skipped，后续新增防止CPU入口误续GPU配置的检查；最新Pod完整回归为86 passed，ruff检查与格式检查通过。最终GPU对照和学习/回放证据汇总于 `outputs/gpu_validation_final/validation.json`；长训练进度以 `outputs/reorient90_gpu` 为准。

## 后台启动与保护

GPU守护复用项目独占锁、心跳、进程组清理、超时、至多一次重试；CUDA训练失败时仅从哈希通过的最新checkpoint恢复。GPU显存使用增长超过24GiB或剩余低于8GiB触发保护；记录Torch显存和设备余量（设备余量也会受其他作业影响）。候选GPU0并非独占，未使用其他卡。

```bash
cd /workspace/GripRecover
CUDA_VISIBLE_DEVICES=0 .tools/bin/uv run --project outputs/gpu_env --no-sync \
  python scripts/pod_guard.py start --gpu-config configs/training/reorient90_gpu.yaml \
  --output outputs/reorient90_gpu --session griprecover-gpu
# 查看、停止继续使用 pod_guard.py status/stop --output outputs/reorient90_gpu
```

Pod删除/重建不会自动恢复这些tmux进程；产物仍需备份。当前所有GPU修改属于用户授权的迁移工作，CPU训练不会被偷偷重新启动。

## 实际迁移验证记录

CPU/GPU相同4初态、20控制步对照已通过：最大关节差0.00016445rad、物体位置差1.63微米、姿态差0.0396°、单步奖励差0.00397；接触指和终止/截断一致。128/512环境纯仿真链路分别约1828/6072转移每秒。

9437184→9961472的GPU学习验证确实改变13个参数张量，Adam步数68665→69945，端到端约3931步/秒；随后GPU恢复至10223616，Adam步数70585。验证所得权重会继续使用，不把它们丢弃后从头重训。GPU产物已回Mac实际完成开发回合，无数值警告；这些是接口与学习链路验证，并非任务成功声明。

正式 GPU 配置以 `source_checkpoint` 指向已验证的最新GPU权重10223616；保留CPU源9437184及每一段迁移来源。最终验证报告已补齐GPU学习、恢复训练与Mac回放记录，并核验源模型哈希。正式队列为 `outputs/reorient90_gpu`，后台会话为 `griprecover-gpu`。

正式启动前，其他作业增加了GPU0负载，最终复测128/512环境纯仿真链路约805/2837步/秒，低于早先空闲时段的1828/6072。先前3931步/秒的PPO端到端速度属于当时实测，不能直接用于当前工期承诺；后续按正式队列 `progress.json` 和 `latest-rollout.json` 更新估计。
