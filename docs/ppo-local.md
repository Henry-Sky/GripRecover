# 本地 PPO 训练与回放

本文保留首次 Reorient PPO 接入与62项测试的历史记录。后续三个任务、71项跨平台测试、Pod 世界模型对比和 Mac 回放均已执行，当前结果见 [阶段一报告](reports/phase-one-comparison.md)。

已接入 Stable-Baselines3 PPO、观察归一化、模型保存、恢复训练、固定控制对照和 Mac 回放。完整测试 62 项通过；这是 CPU 训练链路，不等同于已学会 Reorient。单目标关节轨迹仍是独立的可达性示例，不用于初始化或替代 PPO 的动作。

## 环境与入口

使用 PyPI 稳定发行版 Stable-Baselines3 2.9.2，当前 Mac 锁定 PyTorch 2.16.0。兼容性依据为 [官方包元数据](https://pypi.org/project/stable-baselines3/2.9.2/)、[PPO 文档](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)与 [保存格式说明](https://stable-baselines3.readthedocs.io/en/v2.9.0/guide/save_format.html)。库的主干文档可能更新，实际安装版本以 `uv.lock` 为准。

```bash
# 可选依赖只装到项目 .venv；无新增全局工具
uv sync --locked --extra rl

# 单个短训练；输出目录必须尚不存在，避免覆盖实验
uv run --locked --extra rl python scripts/train_ppo.py --output outputs/ppo_example

# 继续训练，输出到新目录，保留原 checkpoint
uv run --locked --extra rl python scripts/train_ppo.py \
  --resume outputs/ppo_example --output outputs/ppo_example_continued --timesteps 128

# 独立于训练的种子，与固定抓取使用完全相同的物理初始化和目标
uv run --locked --extra rl python scripts/evaluate_ppo.py \
  --checkpoint outputs/ppo_example_continued --output outputs/ppo_example_evaluation.json

# 默认确定性推理；结束后暂停，G 从同一种子重置
uv run --locked --extra rl mjpython scripts/preview.py --task reorient \
  --checkpoint outputs/ppo_example_continued --seed 4000

# 三种子完整集成检查：训练、继续训练、成组评价
uv run --locked --extra rl python scripts/check_ppo.py --output outputs/ppo_smoke

uv run --locked --extra rl pytest -q
```

普通 `uv sync --locked` 不要求安装 RL 依赖；缺少该 extra 时 PPO 测试模块跳过，其余 57 项基础测试仍可用。本机 Codex 沙箱内导入 PyTorch 原生代码曾触发 `Xbyak::Error`，在本机执行权限下已正常运行；没有更改全局设置。图形入口已加载 pilot checkpoint、执行完整 8 秒回合并正常退出，屏幕与 G 键交互仍待人工验收。

## 固定的观察、动作与成功条件

- 首版是无接触特征的普通 PPO（B0），使用仿真状态真值，不是传感器观测策略。
- 输入固定为 60 维：原 `state` 的 53 维，再拼接 `target_pose` 的 7 维。`state` 顺序为关节位置 20、速度 20、物体位置 3、`wxyz` 四元数 4、线速度 3、角速度 3；物体量和目标均在固定掌部坐标系。
- 原环境仍输出并记录接触。接触掩码、力和接触位置不输入此策略，以便后续接触特征 PPO 保持对照清楚。
- 输出沿用 20 维绝对关节目标归一化动作，库与环境按原有限位裁剪；50 Hz 控制、每控制步 10 个物理子步。没有残差控制、专家动作混合或物体外力。
- 使用 SB3 `VecNormalize` 更新训练观察均值/方差，裁剪至 ±10；不归一化奖励。评估和图形推理冻结统计量，使用相同预处理。归一化参数必须与模型一起保存，依据 [官方向量环境与归一化说明](https://stable-baselines3.readthedocs.io/en/v2.9.0/guide/vec_envs.html)。
- Reorient 任务、奖励和成功/失败门槛保持不变：15–25° 正/负目标、3° 容差、连续稳定 1 秒、8 秒上限。没有降低门槛来获得成功率。

## 训练预算、日志与恢复语义

[训练配置](../configs/training/ppo_smoke.yaml)指定 CPU 单环境、单 Torch 线程、两层各 64 单元的 MLP、128 步 rollout、64 的 batch、每 rollout 两个 epoch、512 步初始预算。追加预算必须是完整 rollout 的整数倍，避免实际步数被静默向上取整。正式工程检查固定训练种子 17/18/19，每个追加 128 步；评价种子 4000/4001/4002，见 [检查协议](../configs/evaluation/ppo_smoke.yaml)。这些种子用于工程检查，不是冻结的最终研究测试集。

输出目录含 `model.zip`、`vecnormalize.pkl`、`manifest.json`、`training.json`、`progress.csv` 和 `episodes.monitor.csv`。manifest 记录配置、策略和归一化版本、关节顺序/限位、控制频率、资产来源、任务接口、优化步数和配套文件校验值。加载时检查接口及配套文件，避免混用观察统计或控制映射。

继续训练恢复网络、Adam 状态、环境步计数和归一化统计，**从新回合开始**，重新设置随机种子；不恢复 MuJoCo 中间状态、未完成 rollout 或全部随机数状态，不保证与不中断训练逐步一致。SB3 内部更新计数与 Adam minibatch 优化步数分别记录，不能混为一项。

训练逐步检查非有限观察/动作/奖励和数值警告，避免向量环境自动 reset 清掉警告后误报正常。准备抓取失败会中止并记录原因，没有静默重采样。评估中的初始化失败按相同初态为两个控制器记失败，并保留在所有尝试的分母。

成组评估逐种子检查初始化指纹相同；首个评价种子保留完整轨迹，含请求动作和实际执行动作，使用真实终止观察。向量训练的终止/截断与超时 bootstrap 由 SB3 的 `DummyVecEnv` 和 PPO 处理，沿用环境返回值，不把 8 秒超时改写成掉落。

## 当前验收与后续

已通过真实参数更新、优化器和归一化的保存/恢复、继续训练计数、确定性推理、冻结统计、接口不匹配拒绝及同初态评价测试。

正式检查从 `92cab83671f1994194eb998a96d194f6cfa03478` 的干净工作树运行；版本、逐回合结果及初始化指纹见 [完整检查摘要](ppo-smoke-summary.json)。

| 训练种子 | 初始 → 继续后的环境步 | Adam 优化步 | PPO 成功 / 评价尝试 | 固定抓取成功 / 评价尝试 |
| --- | --- | --- | --- | --- |
| 17 | 512 → 640 | 16 → 20 | 0 / 3 | 0 / 3 |
| 18 | 512 → 640 | 16 → 20 | 0 / 3 | 0 / 3 |
| 19 | 512 → 640 | 16 → 20 | 0 / 3 | 0 / 3 |

合计 1920 个训练环境步、18 个正式评价回合；全部初始化成功，没有数值警告。每个种子的继续训练都改变了 13 个参数张量。PPO 成功率在三训练种子间均值 0、总体标准差 0；预算太小，不能据此判断收敛或学习上限。

三个模型复用相同的三个评价种子。固定抓取的 9 个执行回合只是同一批 3 个目标的重复对照，不是 9 个独立目标；18 个评价回合全部为 8 秒超时，没有记录为成功。每个初始训练只完整经历一个 400 步回合，继续训练从新回合采样 128 步，说明该配置主要检查完整链路。失败结果原样保留，没有继续调整动作、奖励或阈值后覆盖本批数据。

继续训练后的种子 17 checkpoint 另经 Mac 图形入口载入并执行完整回合；checkpoint 与轨迹位于 `outputs/ppo_smoke/seed_17/continued` 等目录，不纳入 Git。可在同一冻结版本重新运行检查脚本生成。

PPO 文件导出与 Mac 回放可用不代表策略成功。下一步先在已证实可达的开发目标上检查训练信号与动作探索，验证学习后角度误差、成功表现的实际变化；再扩展多个目标、方向和角度。任何动作初始化或课程调整必须单独保存配置，保留当前冷启动结果和 3°/1 秒门槛。A800 的驱动、GPU 仿真、跨后端物理对照仍未验收，本轮没有启动服务器训练。
