# GripRecover｜项目实施指导

> 版本：v0.1 · 2026-12-22  
> 项目定位：接触感知世界模型 + 强化学习（WM + RL）  
> 研究对象：五指、每指 4-DoF，共 20-DoF 的灵巧手  
> 开发模式：MacBook 本地开发/调试/预览/演示，A800 服务器训练与批量实验

## 1. 研究目标与范围

**核心研究问题：当某根手指意外失去与物体的接触时，如何利用世界模型预测未来接触及物体运动，并通过强化学习协调其他手指，恢复稳定操作，继续完成原任务？**

暂定论文方向：Contact-Aware World Model Reinforcement Learning for Dexterous In-Hand Manipulation Recovery。

### 1.1 初期边界

- [x] 五指 20-DoF；暂按 20 个可独立命令的关节设计控制接口，实际以模型验证为准。
- [x] 固定手腕、单手、刚体物体、全仿真。
- [x] 优先使用 MuJoCo 生态，状态空间世界模型作为起点。
- [x] MacBook 负责本地开发、单环境调试、可视化及训练策略推理演示。
- [x] A800 负责大规模并行仿真、数据采集、RL/WM 训练、评估与消融实验。
- [ ] 不纳入 P0–P5：机械臂、真实相机/触觉硬件、软体物体、落地后拾取及空中接取。
- [ ] 真机迁移为可选扩展；仿真结论不可直接等同于真机能力。

主要任务：先稳定抓取，再掌内旋转；最终验证旋转过程中发生局部接触失稳时的恢复与任务续接。物体离开可恢复区域时终止回合，不要求重新拾取。

### 1.2 研究假设（待验证）

1. 显式的接触表示能提高世界模型对接触切换及物体运动的预测精度。
2. 模型预测的接触变化和失稳风险能提升 RL 的恢复能力或环境样本效率。
3. 同时优化稳定性与原任务进度，可以避免恢复后形成无法继续旋转的抓取姿态。

已有工作已涉及接触感知模型、扰动恢复及策略优化（见第 10 节）。创新性不能仅建立在“接触图 + RL”的组合上，应通过对照和消融证明预测、接触重分配和任务续接的增益。

## 2. 双环境架构

```mermaid
flowchart LR
    A[MacBook: 开发/单环境 MuJoCo] -->|Git push| G[Git 仓库]
    G -->|Git pull| B[A800: GPU 并行仿真/训练]
    B -->|SSH/rsync: checkpoint 与评估结果| C[MacBook: 策略回放与演示]
    C --> A
```

| 项目 | MacBook | A800 服务器 |
|---|---|---|
| 系统 | macOS Apple Silicon | Linux + NVIDIA CUDA |
| 依赖管理 | uv，Python 3.12 起步 | uv，Python 版本尽量一致 |
| 仿真 | MuJoCo 原生 CPU + Viewer | 优先评估 MuJoCo Warp / mjlab，必要时评估其他后端 |
| 用途 | 模型导入、控制、调试、单元测试、单环境 smoke test | 并行采样、PPO、WM/MBRL 训练、批量评估 |
| 深度学习 | CPU 推理优先；MPS 可选 | CUDA PyTorch（按实际驱动/框架兼容性选择） |
| 作业方式 | 本地终端 | SSH、容器/K8s、持久化卷 |
| 可视化 | 本地 GUI | 默认无界面，不要求远程开启 GUI |

原则：共享任务和观测/动作契约，使用后端适配器隔离仿真实现；不要假设 CPU 与 GPU 后端的接触动力学完全一致。先做相同初始状态/动作及接触事件的对照测试，再进行规模训练。环境吞吐量、接触支持和显存使用经实测后决定并行规模。

## 3. P0：初始化项目（MacBook）

> 下列命令为指导，不代表已在机器上执行。默认从空目录新建；已有仓库不重复初始化。目录路径可调整。建议将 GitHub 仓库先设为 private。

### 3.1 安装开发工具

```bash
# 若未安装 Xcode Command Line Tools，先执行：xcode-select --install
# 假设 Homebrew 已安装；不需要时跳过重复安装
brew --version
brew install uv git
uv --version
git --version
uname -m
```

预期本地架构为 `arm64`。Git 身份若尚未配置，可用真实姓名/邮箱执行 `git config --global user.name ...` 和 `git config --global user.email ...`，不要将密钥或凭据写入项目。

### 3.2 新建 Git + uv 项目

```bash
# 路径示例，根据自己的项目目录习惯修改
mkdir -p ~/Documents/AAA-Projects/GripRecover
cd ~/Documents/AAA-Projects/GripRecover

git init -b main
uv python install 3.12
uv init --package --name griprecover --python 3.12 --no-workspace
uv python pin 3.12
uv add mujoco numpy pyyaml
uv add --dev pytest ruff
uv sync
```

使用 `uv run` 执行项目命令，不必手动激活 `.venv`。将 `pyproject.toml`、`uv.lock`、`.python-version` 提交版本控制。后续若 GPU 框架要求其他 Python 版本，则在确认兼容性后统一调整，不能随意混装全局 Python 环境。

### 3.3 创建目录

```bash
mkdir -p assets/{hands,objects,scenes} configs scripts tests third_party outputs docs
mkdir -p src/griprecover/{envs,robots,contacts,perturb,policies,worldmodels,backends}
```

建议为需要导入的 Python 子包添加 `__init__.py`。起步阶段只需实现实际使用的模块，其余目录作为规划，不必填充无意义的占位代码。

### 3.4 基础仿真 smoke test

```bash
uv run python - <<'PY'
import mujoco
xml = '''<mujoco><worldbody>
  <geom type="plane" size="1 1 0.1"/>
  <body pos="0 0 0.3"><freejoint/>
    <geom type="sphere" size="0.03" mass="0.05"/>
  </body>
</worldbody></mujoco>'''
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
for _ in range(100):
    mujoco.mj_step(m, d)
assert d.time > 0
print('MuJoCo:', mujoco.__version__, 'simulation time:', d.time)
PY

# 本地可视化入口
uv run python -m mujoco.viewer
```

macOS 中，若自编脚本使用 `mujoco.viewer.launch_passive()`，用 `uv run mjpython scripts/preview.py` 运行，以满足渲染线程要求；无 GUI 的测试可继续用 `uv run python`。

### 3.5 Git 忽略与首次提交

追加下列忽略规则（保留 uv 已生成的规则）：

```gitignore
.venv/
__pycache__/
.pytest_cache/
.ruff_cache/
.env
.DS_Store
outputs/
data/
checkpoints/
wandb/
runs/
```

```bash
git status
# 确认无凭据、大型输出、未经许可资产后提交
git add .
git commit -m "chore: initialize GripRecover development environment"
```

在 GitHub 创建空仓库后连接远程（替换为自己的仓库 URL）：

```bash
git remote add origin <YOUR_REPOSITORY_URL>
git push -u origin main
```

**P0 本地验收**

- [ ] Git/uv 版本正常，Python 版本符合 pin。
- [ ] `uv sync` 成功，MuJoCo import 与 `mj_step` 通过。
- [ ] Viewer 正常打开；macOS 自编可视化脚本使用合适入口。
- [ ] 首次提交成功，无虚拟环境、密钥和训练输出入库。
- [ ] GitHub 仓库可访问，服务器后续可 clone。

## 4. P0：A800 服务器环境准备

以既有 Linux/CUDA 容器或 Kubernetes 工作站为训练环境，不将 Mac 文件系统中的 `.venv` 复制到 Linux。

```bash
nvidia-smi
uname -m
python3 --version   # 若系统已有 Python
uv --version        # 若未安装 uv，按官方 Linux 安装指南完成
```

在服务器持久化代码目录（如实际挂载的 `/mnt/codes` 子目录）执行：

```bash
git clone <YOUR_REPOSITORY_URL> GripRecover
cd GripRecover
uv python install 3.12
uv sync --locked
uv run python -c "import mujoco; print(mujoco.__version__)"
```

GPU 依赖由 P2 后端兼容性测试决定；不要在未确认驱动、CUDA 支持及所选后端版本前强行指定某个 PyTorch/CUDA 构建。GPU 专属依赖使用明确的可选依赖组或后端项目锁文件，确保 Mac 普通 `uv sync` 不被 Linux/CUDA 包阻塞。CUDA 可用性、并行步进与无界面运行都必须单独验证。

- [ ] 确认 A800 数量、显存、驱动、CUDA 可用性及容器 GPU 权限。
- [ ] 选定持久化的代码、数据、checkpoint、日志路径并写入本地配置；勿提交服务器凭据。
- [ ] 拉取与 Mac 相同 Git commit，CPU 仿真 smoke test 通过。
- [ ] P2 实测 GPU 后端、PyTorch CUDA、并行环境和接触数据读取。
- [ ] 可导出 checkpoint 和小型评估结果，经 SSH/rsync 下载 Mac。

## 5. 工程结构与接口约定

```text
GripRecover/
├── assets/                 # 自有/授权资产与场景；大文件另行管理
│   ├── hands/
│   ├── objects/
│   └── scenes/
├── configs/                # 任务、仿真、训练配置
├── src/griprecover/
│   ├── backends/           # CPU/GPU 仿真适配器
│   ├── robots/             # 20-DoF 关节命令与状态映射
│   ├── envs/               # 任务、reset/step、reward/termination
│   ├── contacts/           # 接触特征、动态图
│   ├── perturb/            # 扰动注入
│   ├── policies/           # PPO、恢复策略
│   └── worldmodels/        # MLP、接触图模型
├── scripts/                # preview、train_rl、collect_data、train_wm、evaluate
├── tests/                  # 单元、回归、跨后端测试
├── third_party/            # 外部 Git submodule 或固定版本依赖
├── docs/
├── outputs/                # 未纳入 Git 的结果
├── pyproject.toml
├── uv.lock
├── .python-version
└── README.md
```

### 5.1 接口约定

- 使用 Gymnasium 风格 `reset()`、`step(action)`，区分 `terminated` 与 `truncated`；GPU 后端可提供批量接口，不强制使用 Python 单环境循环。
- 动作：统一为归一化 20 维关节目标/增量，再映射到各关节物理限制，P0–P2 首选位置控制。
- 观察：统一关节顺序、单位、坐标系、四元数顺序、归一化参数、控制频率与物理子步数；这些应写入配置并版本化。
- 物体状态：建议以固定掌部坐标系表示相对位姿、速度；旋转误差使用 SO(3) 距离，避免简单欧氏差造成四元数符号错误。
- 随机种子、Git commit、配置、模型资产版本、训练/测试分割和依赖版本应随每次运行保存。
- Checkpoint 同时保存模型结构版本、权重、观察/动作归一化参数及控制接口元数据；Mac 推理必须使用同一组契约。

### 5.2 20-DoF 模型候选

优先考察已公开 MJCF 的五指模型，再根据目标硬件适配自定义模型：

- ROBOTIS HX5-D20：[官方仿真说明](https://docs.robotis.com/docs/systems/hx5_d20/simulation/)、[GitHub](https://github.com/ROBOTIS-GIT/robotis_hand)。
- Wuji Hand：[官方模型仓库](https://github.com/wuji-technology/wuji-description)。

选择标准：实际受控关节数、独立驱动情况、固定手腕支持、碰撞体质量、关节限位、力矩限制、模型许可、GPU 后端兼容性。外部资产固定到具体 commit，核查许可后通过 submodule 或明确记录来源的方式管理；不把 16-DoF 四指模型作为最终研究平台。

## 6. P1–P3：仿真任务、扰动与 RL 基线

### 6.1 P1 模型与仿真平台

- [ ] 选择五指模型，加载单只右手并固定手腕。
- [ ] 验证 20 个关节的命名、控制方向、限位及独立命令映射；不要仅用 `model.nq == 20` 判断，物体自由关节可能增加状态维度。
- [ ] 分离视觉网格与碰撞体，记录摩擦、质量、惯量、接触参数。
- [ ] 添加立方体、圆柱、球体；复现稳定初始抓取状态/姿态库。
- [ ] 实现 `preview.py`，可读出关节状态、可视化接触点和轨迹。
- [ ] 实现无界面步进、reset、随机种子及接触读取测试。

验收：单指控制不会误驱动其他关节；模型无明显初始穿透；合法 reset 后状态有限且可重复；Mac 能播放手指运动及物体交互。

### 6.2 P2 正常操作任务

先稳定抓取（Hold），再掌内目标姿态调整（Reorient），最后连续目标轴旋转（Rotate）。首个对象采用立方体，固定手腕掌心向上；后续增加姿态、对象几何、质量、摩擦及扰动多样性。

| 任务 | 观察/目标 | 成功条件（示例，需实测确定阈值） |
|---|---|---|
| Hold | 当前手/物体状态、保持姿态 | 在预定时间内不掉落且位置/速度稳定 |
| Reorient | 目标四元数与当前状态 | 到达目标容差且持续若干控制步 |
| Rotate | 目标旋转轴、方向或进度 | 有效轴向旋转达到目标且不掉落 |

训练 PPO 基线，奖励由任务进度、保持稳定、跌落惩罚、动作平滑/能耗组成，避免仅鼓励增加接触力。使用位置/关节限位、力矩上限与合理接触力约束。先 Mac 单环境调试，再 A800 headless 批量训练；常规仿真器是数据来源，而不是所学习的世界模型。

- [ ] 通过环境 API、维度与奖励测试。
- [ ] 本地小步数 smoke test 能运行完整 episode（不要求收敛）。
- [ ] 服务器 GPU 后端通过关节映射、接触事件与短轨迹对照测试。
- [ ] 完成 PPO 训练，保存学习曲线和可复现 checkpoint。
- [ ] 将策略与观察/动作归一化文件下载至 Mac 做回放演示。

### 6.3 P3 局部接触失效基准

初期不把硬件故障和一般接触失效混为一谈。优先采用自然扰动与短时单指失去接触两类实验。

| 扰动 | 实现 | 用途 |
|---|---|---|
| 外力/力矩扰动 | 对物体施加有限持续时间随机扰动 | 自然接触变化与失稳 |
| 单指接触解除 | 短时对指定指施加受限的控制目标覆盖，使其离开当前接触 | 可控制的局部失效实验 |
| 摩擦变化 | 改变物体/局部接触材料参数；记录施加方式 | 泛化与鲁棒性测试 |
| 单指长期不可用 | 限制目标手指命令，保持其他手指可控 | 可选的容错扩展，单独报告 |

触发时机：稳定抓取或旋转阶段中采样；不要仅在 reset 时加扰动。优先对原先实际接触的手指注入扰动，记录指 ID、随机种子、注入时间/强度及持续时间。覆盖控制的真实动作与策略原始输出必须分别记录，作为世界模型训练输入时使用实际执行动作。

定义接触失效为：先前有效接触在一定时间窗内中断，结合物体运动与任务风险判定；正常 finger-gaiting 中主动切换接触并不天然等于故障。建议用接触阈值/滞回以及连续控制步判定，以降低接触抖动影响。

定义恢复成功为：在预设恢复窗口内重新进入可控、稳定的物体状态（不要求恢复原接触拓扑），且在后续窗口继续完成原任务进度。掉落或物体离开可达区域判失败。各阈值与窗口在验证集确定，固定后用于不同方法比较。

- [ ] 保存统一扰动配置和事件标签。
- [ ] 记录每个方法的掉落、稳定恢复及任务续接，避免把仅接住算成完整恢复。
- [ ] 训练同等扰动条件的 PPO baseline，保障公平对比。

## 7. P4–P5：世界模型与核心算法

### 7.1 P4 数据集与最小世界模型

采集 `(s_t, a_t, s_{t+1}, r_t, terminated, truncated)` 及接触特征、事件标签，并保存上一节的扰动信息。数据来自正常策略、探索及扰动回合，应覆盖成功和失败恢复轨迹；训练/验证/测试按 episode、对象实例或扰动组合划分，避免相邻时间步泄漏。

先实现动作条件 MLP 动力学模型作为预测基线。输入包括 20 维关节位置/速度、物体相对位姿/速度、接触表示及 20 维动作；输出预测下一状态（可预测残差）、奖励、终止风险以及接触变化。维度/坐标系以实际模型为准，不硬编码 `nq` 或接触总数。

### 7.2 动态接触图（拟研究方法）

```mermaid
flowchart TD
    A[手指/物体状态 + 动作] --> B[手指及物体动态图编码]
    B --> C[动作条件图动力学模型]
    C --> D[未来物体/关节状态]
    C --> E[接触建立与解除概率]
    C --> F[失稳/奖励预测]
    D --> G[候选动作搜索或想象训练]
    E --> G
    F --> G
    G --> H[执行动作并获取真实仿真反馈]
    H --> A
```

P0 级表示可先用五个指节点加一个物体节点，并保留手掌接触的聚合特征（或额外手掌节点）。每条手指—物体候选边表示接触、位置、法向/切向力、滑移速度及相对几何。即使未接触也保留候选边和有效掩码，模型才能预测新接触建立；需要更精细时按指节/手掌区域细分或使用多接触点集合聚合。接触力、滑移与距离需以一致局部坐标系表达；接触不存在时掩码无效观测。

建议损失项为状态预测、接触分类、有效接触力/滑移回归、奖励/终止预测；多步预测误差用于评估和后续训练。先在普通 MLP 与接触向量增强 MLP 上建立对照，再判断 GNN 是否必要，避免直接上复杂结构。

### 7.3 P5 强化学习与世界模型结合

采用分级实现，先证明模型对恢复决策的价值，再升级算法：

1. **预测特征辅助 PPO（诊断性基线）**：将预测的接触风险或未来隐状态作为策略输入；该方法不等同于严格的模型式 RL。
2. **模型辅助在线规划**：由策略产生候选动作序列，世界模型短时 rollout 评分，结合奖励、任务进度、失稳风险、动作约束及模型置信度选择执行动作，然后重新观测与规划。可作为首个真正利用模型预测进行控制的方案。
3. **想象轨迹策略学习（进阶）**：在对多步预测可靠性有验证的前提下，利用短模型轨迹训练 Actor-Critic，或研究可微分 WM 策略梯度；必须避免长期模型误差被策略利用，可用模型不确定性和真实数据更新控制 rollout 长度。

恢复策略不一定需要与正常策略完全分离；首先验证统一策略是否足够，再做分层/残差策略对照。策略推理时仅使用定义好的观察，不能读取未来扰动标签或未来接触真值；若比较状态真值模型与传感器观测模型，应明确标注可获得信息差异。

建议奖励结构：任务进度 + 稳定性 + 任务兼容的接触恢复 − 掉落惩罚 − 动作/力代价。各权重需调试且固定记录，不把“接触数最多”直接设为唯一奖励，防止策略锁死手指而无法旋转。

- [ ] WM 单步预测、接触分类评估、固定测试集多步 rollout 通过。
- [ ] 比较普通状态向量、接触向量与接触图的增益。
- [ ] 模型辅助规划或想象训练完成，在独立测试集评估恢复能力。
- [ ] 导出可在 Mac 单环境运行的策略 checkpoint 及最小观测预处理配置。

## 8. P6：对比、消融与实验记录

| 编号 | 方法 | 验证目的 |
|---|---|---|
| B0 | 普通 PPO | 未增强基线 |
| B1 | PPO + 同等扰动/数据采样条件 | 单纯扰动训练的贡献 |
| B2 | PPO + 显式当前接触特征（无 WM） | 当前接触信息的贡献 |
| B3 | 普通 MLP 世界模型 + 同样的模型辅助控制 | 世界模型的贡献 |
| B4 | 接触向量 WM + 同样的模型辅助控制 | 显式接触监督的贡献 |
| Ours | 动态接触图 WM + 模型辅助 RL/规划 | 图表示及预测控制的联合贡献 |
| 消融 | 去接触预测、去失稳预测或去续接奖励 | 关键模块的贡献 |

统一观察、动作约束、奖励、初始状态、扰动分布和测试预算；尽可能匹配训练环境步数、模型规模，并额外报告真实运行时间与模型训练成本。建议每个方法至少 3 个随机种子起步，后续依方差增加，报告均值与离散程度，不只展示最好一次。

| 指标 | 定义 |
|---|---|
| 恢复成功率 | 扰动后在指定窗口内恢复稳定的回合/有效扰动回合 |
| 任务续接成功率 | 扰动后恢复且完成剩余任务的回合/有效扰动回合 |
| 掉落率 | 物体掉落或离开恢复区域的回合/评价回合 |
| 恢复时间 | 失稳事件至稳定恢复的时间，同时报告未恢复比例 |
| 原任务进度 | 扰动前后目标位姿/轴向旋转进度及完成率 |
| 接触预测 | 接触建立/解除事件 F1、精确率、召回率，可按手指分别统计 |
| 状态预测 | 物体位置误差、SO(3) 姿态误差，多预测步长分别评估 |
| 样本效率 | 达到指定任务/恢复成功率所需的真实仿真环境交互步数 |
| 计算效率 | 训练 GPU 小时、推理和规划延迟、并行采样吞吐量 |
| 泛化 | 未见物体、未见扰动强度/组合、不同手指失效下的表现 |

所有阈值为拟定研究设置，应通过任务可行性和基线实验确定，不在开题阶段承诺固定性能数值。

- [ ] 统一测试清单、保存固定随机种子及未见物体分割。
- [ ] 产出学习曲线、恢复时间/成功率图、接触变化可视化及失败案例。
- [ ] 生成至少一段可复现的 Mac 本地演示：正常旋转 → 单指接触失效 → 多指补偿 → 恢复旋转。
- [ ] 整理论文方法、局限及实验记录；若有真机条件再开启 P7。

## 9. 里程碑与 Codex 交接方式

| 阶段 | 产物 | 下一阶段启动条件 |
|---|---|---|
| P0 | Git + uv 项目、MuJoCo smoke test、双端环境报告 | 基础环境通过 |
| P1 | 固定手腕 20-DoF 仿真平台与预览 | 模型/接触验证通过 |
| P2 | GPU 训练适配、正常操作 PPO 权重 | 正常操作基线稳定可复现 |
| P3 | 失稳任务、扰动增强 PPO、统一评估器 | 能复现有效局部失稳并区分成功/失败 |
| P4 | 数据集、MLP 与图世界模型、预测对照 | 测试集预测结果与误差分析 |
| P5 | 模型辅助恢复策略、可回放权重 | 与基线的闭环对照实验 |
| P6 | 实验图表、消融、演示、论文材料 | 结论有证据支持 |
| P7（可选） | 真机系统辨识、传感器观察与部署 | 单独制定硬件安全及标定方案 |

每个阶段作为独立 Codex 任务推进：先阅读本文件、检查当前仓库与现有环境，再只实现当前阶段；运行测试、记录实际执行命令/结果/未解决问题，最后提交小粒度 Git commit。不要在 P0 提前实现 P4/P5 网络，不要把未经测试的 GPU 依赖直接写死。

**下一次 Codex 工作提示词：**

> 依据 GripRecover 项目实施指导，只执行 P0 本地初始化。先检查 macOS 上 Homebrew、Git 和 uv 的现状，不重复安装；在我确认的父目录中创建新 Git 项目，使用 Python 3.12 和 uv 安装 MuJoCo，完成无界面仿真 smoke test 与 Viewer 启动验证，生成 README 和合理的 .gitignore。报告实际测试结果、Git 状态及下一阶段任务。不要自行启动服务器训练。

## 10. 参考工作与技术资料

- WM-Craftnet（CoRL 2026）：循环视觉触觉世界模型作为 PPO 状态估计，已展示扰动恢复；[项目](https://wmcraftnet.github.io/) / [论文](https://arxiv.org/abs/2609.07002)。
- ContactForge（2026 预印本）：接触感知可微分世界模型与想象轨迹策略优化；[论文](https://arxiv.org/abs/2612.11705)。
- CADRE（IROS 2026）：动态接触恢复，强调恢复到可继续原任务的配置；[项目](https://cadrecatching.github.io/) / [论文早期版本](https://arxiv.org/abs/2510.14768)。
- HANDFUL（2026 预印本）：手指资源感知的顺序灵巧操作；[论文](https://arxiv.org/abs/2604.25126)。
- DreamerV3：想象轨迹与模型式 RL 基础；[论文](https://www.nature.com/articles/s41586-025-08744-2)。
- TD-MPC2：潜空间模型预测控制与 RL；[项目](https://www.tdmpc2.com/)。
- [MuJoCo Python 官方文档](https://mujoco.readthedocs.io/en/latest/python.html)、[uv 安装指南](https://docs.astral.sh/uv/getting-started/installation/)、[uv Python 管理](https://docs.astral.sh/uv/guides/install-python/)、[uv 命令文档](https://docs.astral.sh/uv/reference/cli/)。

新近预印本的完整实验与可复现性需要在正式开题前核查。本指南是实施计划，尚未创建实际 GripRecover 仓库、安装依赖、训练模型或获得实验结果；后端、硬件模型、研究创新性及阈值仍需验证。
