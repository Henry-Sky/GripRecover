# GripRecover

GitHub 私有仓库：[Henry-Sky/GripRecover](https://github.com/Henry-Sky/GripRecover)。

研究五指 20-DoF 灵巧手在局部接触失稳后，如何利用接触感知世界模型与强化学习恢复稳定并继续原任务。

阶段一工程流程已跑通：Mac 三任务 PPO、交互数据、Pod 世界模型与辅助 PPO、同平台对比及模型回 Mac 回放。Mac/Pod 均为 71 项测试通过；GPU 物理后端尚未实现。研究范围和阶段验收见 [项目实施指导](GripRecover_项目实施指导.md)，协作约定见 [AGENTS.md](AGENTS.md)。

实际结果见 [阶段一对比实验报告](docs/reports/phase-one-comparison.md)：Pod 上 Hold 两方法均 3/3，Reorient/Rotate 均 0/3，当前没有成功率提升证据。

后续方案见 [落地计划（待审查）](docs/implementation-plan.md)，包含硬件建模依据、对齐验收与分阶段交付。

三个 PPO 基线的起点、目标、成功/失败条件、观察与评价方式见 [任务定义](docs/ppo-task-definitions.md)。三个环境均已实现工程入口；Rotate 的物理可达性和策略效果仍待验证。

已执行的 [阶段一流程](docs/phase-one.md) 为：本机三任务 PPO → 交互数据 → Pod 世界模型与辅助 PPO → 同平台对比 → Mac 回放。后续学习效果与研究对照见 [后续规划](docs/roadmap-current.md)。

## 本地使用

首次获取代码（需有仓库访问权限和 GitHub SSH 身份）：

```bash
git clone git@github.com:Henry-Sky/GripRecover.git
cd GripRecover
uv sync --locked
```

在项目根目录执行：

```bash
uv sync --locked
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Python 固定为 3.12，本机复用现有 uv 管理的 3.12.13。依赖安装到 `.venv/`，下载与构建缓存放在 `.cache/uv/`；两者均不纳入版本控制。无需激活虚拟环境。

`pyproject.toml` 的 uv 配置禁止自动下载 Python。其他机器可按 [Pod 运行说明](docs/pod-runbook.md) 显式安装项目内解释器；项目外全局安装仍由用户手动完成。环境检查结果和 Homebrew 安装命令见 [本地环境记录](docs/local-environment.md)。

版本控制、远端地址和同步命令见 [Git 配置记录](docs/git-setup.md)。

## 仿真与预览

基础测试加载 `assets/scenes/smoke.xml`，验证重力、地面接触、数值有限性及稳定落地，模拟 1000 个物理步（2 秒）。此场景只用于环境验证，不包含灵巧手。

打开预览：

```bash
uv run --locked python -m mujoco.viewer --mjcf=assets/scenes/smoke.xml
```

Wuji 手模型的预览与控制测试：

```bash
# 默认手动控制，展开右侧 Control，拖动关节执行器滑块
uv run --locked mjpython scripts/preview.py

# 自动逐关节演示
uv run --locked mjpython scripts/preview.py --demo

uv run --locked python scripts/check_hand.py
```

滑块数值是关节目标角度（rad）。默认模式会保留手动输入；`--demo` 自动覆盖目标，`--static` 锁定初始姿态。修改后请关闭旧的预览进程并重新启动。手掌和手腕固定，关节控制请使用右侧 Control，而非拖动掌体。

模型与资产已固定上游版本，细节和测试结果见 [手模型说明](docs/robot-model.md)。已验证静态渲染，`mjpython` 预览程序运行并正常退出；交互窗口的屏幕观察尚未验收。macOS 自编脚本若使用 `mujoco.viewer.launch_passive()`，应通过 `uv run mjpython <脚本路径>` 启动。

Mac 用于单环境开发与展示，A800 用于后续并行训练。PyTorch 与 PPO 为可选项目依赖；CUDA 构建与 GPU 仿真后端尚未选定，待服务器实际验证。

## 立方体与 Hold

```bash
# 手动调节关节；按 G 恢复初始抓取
uv run --locked mjpython scripts/preview.py --task hold

# 固定抓取目标回放；此模式覆盖手动输入
uv run --locked mjpython scripts/preview.py --task hold --static

# 无界面完整回合验证
uv run --locked python scripts/check_hold.py --episodes 10
```

物体使用自由关节，通过重力与接触获得初始抓取。固定目标控制在 10 个微小初始扰动回合中均满足连续 3 秒保持条件，这是工程验证；尚未训练策略或验证失稳恢复。观察、成功条件与结果见 [Hold 任务说明](docs/hold-task.md)。

## 圆柱、球与控制对照

```bash
uv run --locked mjpython scripts/preview.py --task hold --object cylinder
uv run --locked mjpython scripts/preview.py --task hold --object sphere
uv run --locked python scripts/evaluate_hold.py
```

已将物体、抓取姿态和初始变化分开配置，并实现固定目标、开手和随机动作的相同初始化对照。定义与统计方式见 [多物体 Hold 说明](docs/hold-objects.md)。

改进前的 900 项工程对照已完成：每种物体 100 次初始化设置下，固定目标保持成功为立方体 100、圆柱 85、球 100；圆柱的 14 次初始化失败仍保留在分母中。结果不代表学习或恢复能力，详见 [完整分条件结果](docs/hold-baselines-results.md)。

圆柱默认准备抓取已依据开发集冻结改进。在新的种子 200–219、五种变化下，同一批 100 次尝试的原姿态初始化/保持为 80/77，新姿态为 100/100；原姿态及验证协议见 [圆柱抓取记录](docs/cylinder-grasp.md)。

## Reorient 原型

```bash
uv run --locked mjpython scripts/preview.py --task reorient

# 自动播放已验证的 seed=0 单轨迹；结束后暂停，G 从初始抓取重放
uv run --locked mjpython scripts/preview.py --task reorient --replay

# 无界面重新初始化并保存完整轨迹
uv run --locked python scripts/replay_reorient.py
```

默认手动调节关节，青色框为目标姿态。`--replay` 通过受限关节命令完成一个约 15° 的目标，尚无收敛的通用调姿策略。任务语义见 [Reorient 说明](docs/reorient-task.md)，轨迹证据与适用范围见 [可达性记录](docs/reorient-reachability.md)。

## 本地 PPO 短训练

```bash
uv sync --locked --extra rl
uv run --locked --extra rl python scripts/check_ppo.py --output outputs/ppo_smoke
```

包含三训练种子的采样、优化、保存、继续训练和同初态固定抓取对照。训练预算用于检查工程链路，不保证任务成功。单独训练、模型回放、观察契约和恢复语义见 [本地 PPO 说明](docs/ppo-local.md)。
