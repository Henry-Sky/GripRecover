# GripRecover

GripRecover 研究五指灵巧手在持续掌内旋转过程中发生局部接触失稳后，如何利用世界模型预测接触变化与物体运动，协调其他手指恢复可控状态，并继续旋转任务。

项目使用 B2_v4 灵巧手、mjlab 和 MuJoCo Warp，限定为固定手腕、单手、20 个独立关节、刚体物体的仿真实验。首版直接采用持续 Cube Yaw 的任务与训练方案，完成 B2_v4 必要适配。

P0/P1 已完成：源码复制、依赖锁定、B2_v4 实体接入、全状态抓取缓存、任务注册与 GPU 冒烟（见 GUIDE 第 8.1/9 节与 EARLY_LESSONS 第 9 节）。P2 持续 Yaw 训练已启动：单卡至迭代 100，多卡续训因训练 Pod 被回收中断；断点 model_100 保留在 `ckpts/b2v4_yaw_five_finger_v1/`，新 Pod 上可自动续训。历史手写管线的结果不能作为当前实现的验收结果。

## 研究流程

工程与源码复制 → B2_v4 适配、抓取缓存与物理预检 → 持续 Cube Yaw PPO → 旋转失稳基准 → 世界模型 → 模型辅助恢复 → 对比与消融。

抓取保持用于缓存审计。首版学习固定方向的持续偏航，课程只调整惩罚权重，以净偏航速度、分窗表现、失败与掉落、净圈数评估。反向 Yaw、三维调姿和真机为后续可选扩展。

## 项目文档

| 文档 | 职责 |
| --- | --- |
| [项目指导](docs/GUIDE.md) | 技术方案、复制范围、阶段交付、任务定义和验收标准 |
| [项目约束](docs/CONSTRAINTS.md) | 研究边界、目录规则、环境、接口与实验约定 |
| [早期经验](docs/EARLY_LESSONS.md) | 历史结果及条件、失败教训和当前流程调整 |

README 提供项目入口；具体参数和验收以指导、约束为准。新增结论连同种子、条件和关键数字更新到经验文档。

## 目录职责与约束

项目根目录就是 GripRecover。核心代码按运行平台组织：跨平台通用在 `common/`，macOS 原生在 `mac/`，Pod GPU 栈在 `pod/`；手模型实现集中在 `model/config/<代号>/`，由 `configs/embodiment.yaml` 选择。下表包含当前已有目录和后续规划；按当前阶段需要增加文件，不提前实现后续模块。

各目录必要时可根据功能划分子目录，保持职责清晰；按实际需要增加层级，避免重复实现和无用的空目录。

| 路径 | 功能 | 放置约束与状态 |
| --- | --- | --- |
| `docs/` | 项目指导、约束与经验 | 已有；只保留上述三份 Markdown，原始结果不放这里 |
| `model/asset/b2v4/` | 手部资产（MJCF、URDF、网格） | 只读，99 个文件；派生内容写在代码中 |
| `model/config/b2v4/` | 手实现：spec.py（原生派生与共享常量，Mac 可导入）、entity.py（mjlab 绑定，仅 Pod） | 已有；任务代码经 `hands` 工厂按代号访问，不直接 import 具体手 |
| `common/` | 跨平台通用：入口运行检查、任务注册、物理指纹 | 已有；不依赖 GPU 栈，两端共用 |
| `mac/` | macOS：numpy Actor 前向、原生回放状态 | 已有；预览使用，不 import GPU 栈 |
| `pod/` | Pod：任务 mdp、增量动作、训练/回放/评估运行器 | 已有 Yaw 核心模块；P3 加 `pod/tasks/perturb/`，P4 加 `pod/contacts/`、`pod/world_model/` |
| `scripts/` | 训练、回放、缓存生成、评估与渲染入口 | 已有训练、回放、列表与评估入口（验证驱动 `verify.sh` 在 `tests/`）；P4 再增加世界模型入口 |
| `configs/` | 纯数据配置：YAML 参数（embodiment/训练配方/任务环境/随机化，可注释）+ JSON 初值快照 | 已有；环境/随机化/PPO/注册工厂在 `pod/tasks/cube_yaw/cfg.py`、`pod/tasks/*_task.py`、`pod/runners/ppo_cfg.py` |
| `tests/` | 当前阶段的功能与接口验证 | 已有工程检查、场景检查与 Linux Yaw 数学/配置测试；物理对照在 P1 增加。测试与验证代码及驱动只放 `tests/` |
| `data/` | 抓取缓存、轨迹和数据集 | 规划；不入 Git，保存来源、种子、划分和资产版本 |
| `ckpts/` | 本地保留的策略与模型检查点 | 当前为空；不入 Git，权重须配套归一化、配置和接口元数据 |
| `logs/` | 训练日志、TensorBoard 和运行配置快照 | 规划；不入 Git，记录版本、种子、课程权重和运行进度 |
| `outputs/` | 评估结果、原始指标、图表与渲染 | 规划；不入 Git，可复核结论摘要写入经验文档 |

根目录保存 README、`.gitignore`、`pyproject.toml`、`uv.lock`、`.python-version` 和复制代码所需的 `LICENSE`、`NOTICE`。依赖锁文件、源码、测试和必要配置纳入版本管理。

## 本地开发

Python 3.12，依赖使用 uv。Mac 默认只安装原生 MuJoCo 和开发依赖，Linux 按同一锁文件安装固定 CUDA 栈。

```bash
export UV_CACHE_DIR="$PWD/.uv-cache"
uv sync --locked
bash tests/verify.sh
```

`verify.sh` 执行静态检查、当前平台测试、任务列表和入口帮助。Linux 专用测试在 Mac 跳过。`scripts/list_envs.py` 当前会明确提示尚无可运行 B2_v4 任务；P1 完成实体与缓存绑定后，通过 `configs/*_task.py` 注册。

### 场景预览

Mac 原生 MuJoCo 即可预览 B2_v4 + 立方体场景，无需 mjlab 和 GPU。场景由 `model/config/b2v4/spec.py` 程序化派生（手腕摆位、双掌部碰撞盒、`palm_frame` 坐标系、碰撞掩码、25 mm/35 g 立方体），原始资产保持只读：

```bash
uv run scripts/preview.py                  # 打开交互查看器（默认 pregrasp 占位姿态，先沉降 1.5 s）
uv run scripts/preview.py --pose home      # 五指伸直的关键帧
uv run scripts/preview.py --no-view --dump # 无窗口编译检查，并把派生 MJCF 导出到 outputs/
uv run scripts/preview.py --checkpoint-file ckpts/b2v4_yaw_p2_fix/model_350.pt  # Mac 端策略回放（自动 torch 自举 + mjpython）
```

命令示例与参数解释见脚本头部注释；Mac 端负责预览、Pod 端负责训练（约束见 CONSTRAINTS 第 3 节）；查看器内可切换渲染分组，掌部碰撞盒显示为半透明蓝。`--dump` 生成的 `outputs/preview/preview_cube_yaw.xml` 使用绝对网格路径，可单独复核：

```bash
uv run python -m mujoco.viewer --mjcf=outputs/preview/preview_cube_yaw.xml
```

预览关键帧均为占位姿态，正式抓取位由 P1 全状态抓取缓存提供。

P1 的真实 GPU 冒烟使用 `bash tests/verify.sh --gpu`，执行 256 环境、2 次迭代。当前 P0 检查不等同于该冒烟，也不代表物理验证完成。P0 实际命令、结果和剩余条件见[指导第 8.1 节](docs/GUIDE.md#81-p0-执行记录)。

策略回放按键：`R` 恢复缓存抓取与观察历史，空格暂停/恢复策略（暂停策略后物理继续，可用右侧 Control 滑条手动接管），`N` 在手动模式前进一步并冻结物理，`[` / `]` 减速/加速（0.125–4 倍），`H` 显示帮助。默认按真实时间回放；物块掉落、位置越界或数值异常会暂停，按 `R` 复位。

## 开发与实验约束

- 代码、配置、文档的修改、提交和推送全部在本地 Mac 执行。Pod 仅通过 `git pull --ff-only origin main` 同步并运行，不在远端修改项目文件或提交、推送；环境适配也先在本地维护后同步。运行缓存、日志和检查点按规定目录生成，模型资产按授权单独传输。
- 依赖由 uv 管理。Mac 用于开发、原生 MuJoCo 模型检查和纯函数测试；Linux Pod 用于 mjlab、GPU 仿真与训练。Linux/CUDA 依赖通过环境标记隔离。
- 每次推进当前指定阶段，前置检查通过后再进入下一阶段；可调参数、频率、单位、坐标系和动作接口统一配置并版本化。
- 正式训练前完成模型检查、CPU 单环境、批量对照、CPU/GPU 短轨迹与接触对照，以及 Yaw 学习冒烟。
- 区分工程预检、开发评估和最终盲测。初始化失败计入分母；净偏航排除 reset 跳变，往复运动相互抵消；正式方法比较至少使用三个训练种子。
- Pod 仅使用一张共享 GPU，不操作其他作业；训练结果与检查点及时取回。启动服务器作业前核对代码与环境。
- 不在项目外新建目录，不制作备份包；不提交凭据、虚拟环境、依赖缓存及大型运行产物。复制代码保留许可证与已有版权声明。

`.gitignore` 屏蔽本地环境、缓存、数据和运行产物；它不负责结果备份，也不能移除已经被 Git 跟踪的敏感文件。

## 五指初值独立实验

本地预览：`uv run scripts/preview.py --grasp-config configs/five_finger_initial.json`。

使用该初值回放权重：`uv run scripts/preview.py --checkpoint-file ckpts/b2v4_yaw_five_finger_v1/model_100.pt --grasp-config configs/five_finger_initial.json`。

新任务 `Mjlab-B2v4-Cube-Yaw-FiveFinger` 从同一份 JSON 恢复完整初态，实验目录为 `logs/rsl_rl/b2v4_yaw_five_finger_v1/`，种子 73118，从零训练。该单初态不再独立随机旋转、缩放或平移物块；保留原来的物理参数随机化和 PPO 配方。旧任务和旧缓存不变。

Pod 端启动（先 `git pull --ff-only origin main` 同步）：

```bash
bash scripts/pod/train_five_finger_dist.sh 1              # 单卡
bash scripts/pod/train_five_finger_dist.sh <N卡>          # 多卡 torchrun 数据并行（总环境数 4096 按卡均分，自动断点续训）
nohup bash scripts/pod/watchdog.sh <N卡> 5000 > /dev/null 2>&1 &   # 看护：进程退出且未到迭代上限时自动续训
```

CPU 线程按 `128/N` 分配；追加 `--agent.resume False` 可强制从零训练。
