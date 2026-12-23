# 多物体 Hold 与训练前对照

本阶段扩展立方体、圆柱和球的正常保持任务，建立固定目标、开手和随机动作的成组比较。恢复策略、PPO 和服务器训练不在本阶段范围内。

## 配置与语义

- `configs/objects/{cube,cylinder,sphere}.yaml`：几何、质量、摩擦、外观与朝向指标。
- `configs/grasps/wuji_*.yaml`：各形状的初始位置、世界坐标四元数与 20 个关节目标。当前候选命令相同，适用性按形状分别检查，不假定它们都成功。
- `configs/tasks/hold.yaml`：任务配置格式升级为 v2，包含对象/姿态选择、重置变化和稳定判定。原立方体 nominal 的几何、初始噪声、控制命令及成功门槛保持原设置。
- `configs/evaluation/hold_baselines.yaml`：成组评估清单；固定工程种子 100–119，与原立方体 0–9 回归清单分开。它们已用于工程检查，不作为未来论文的未见测试集。

物体均为 50 g 的自由刚体：立方体边长 50 mm；圆柱半径 25 mm、高度 50 mm；球半径 28 mm。尺寸遵循 [MuJoCo geom 定义](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom)。

立方体沿用仿真状态的完整四元数朝向目标；无标记圆柱按无向轴线的倾斜误差判断，忽略轴向自转；无标记球不考核朝向。圆柱的稳定角速度也只计算轴线倾斜，球不以自转判不稳定；实际角速度仍保留在 `info`。这些是各自的 Hold 语义，不能把不同形状的朝向误差直接平均比较。

当前观察形状保持不变，仍为 20 维动作及固定掌部坐标系的仿真状态/接触数据。任务配置格式与观察接口版本分别管理。

## 重置变化

| 名称 | 位置各轴噪声 | 初始朝向角度 | 质量倍率 | 滑动摩擦倍率 |
| --- | --- | --- | --- | --- |
| nominal | ±0.5 mm | 0 | 1 | 1 |
| position | ±2 mm | 0 | 1 | 1 |
| orientation | ±0.5 mm | ±0.1 rad | 1 | 1 |
| physics | ±0.5 mm | 0 | 0.8–1.2 | 0.8–1.2 |
| combined | ±2 mm | ±0.1 rad | 0.8–1.2 | 0.8–1.2 |

朝向噪声围绕物体局部随机轴施加。质量变化按同一倍率缩放惯量，滑动摩擦独立变化，扭转/滚动摩擦保持基准值；每次 reset 从名义参数恢复，调用 [mj_setConst](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-setconst) 更新常量，不累计上次倍率。采样参数随报告保存。

物体材质优先级为 1，高于手部/地面的默认 0，使采样摩擦实际作用于接触约束；否则默认的最大值合并会把低于手部摩擦的采样盖住。已增加直接读取 `contact.friction` 的检查。名义摩擦不变；未完成的修正前清单单独保留，不作为最终评估结果。

重置准备仍为真实物理闭合和沉降。现在要求准备结束后已满足稳定/有效接触条件；初始穿透、掉落、数值警告或未形成稳定抓取通过 `HoldResetError` 显式报告，不静默重采样。这个更严格的合法初始化检查与原先只排除掉落的判断有区别，统计时单独报告。

## 对照与分母

- `fixed`：持续发送各对象的参考关节目标。
- `open`：持续发送裸手初始位置目标，检查松开后结果。
- `random`：从完整归一化动作范围均匀采样，每 10 个控制步更新一次，使用独立固定随机数流。这是控制影响检查，不是训练策略。

同一对象、变化和 seed 对所有控制器使用相同初始化；评估器比较物体/手部状态、控制、质量、惯量、摩擦与目标位姿的指纹，发现差异即报错。初始化失败会为每个控制器保留失败记录，但同一个失败 seed 不反复抽样或重试。

每组同时报告总尝试数、合法初始化数、初始化失败原因、全部尝试成功率，以及合法初始化后的成功率。若没有合法初始化，条件成功率为 null。正式回合的成功、掉落/离开区域、超时和数值警告分别统计。

每组第一个合法种子若恰为清单首 seed，会保存其动作、实际执行动作、接触和物体轨迹；其他回合保存完整统计与初始化参数。输出采用原子替换，并用 `complete` 区分中间结果和完成结果。

## 运行方式

```bash
# 交互预览；保持默认手动模式，G 键恢复该形状的准备抓取
uv run --locked mjpython scripts/preview.py --task hold --object cylinder
uv run --locked mjpython scripts/preview.py --task hold --object sphere

# 固定目标回放（会覆盖滑块）
uv run --locked mjpython scripts/preview.py --task hold --object sphere --static

# 严格的单物体参考控制 smoke test，任一失败时非零退出
uv run --locked python scripts/check_hold.py --object cylinder --episodes 10

# 快速检查：每组 1 个种子，共 45 个控制回合
uv run --locked python scripts/evaluate_hold.py --episodes 1 --output outputs/hold_baselines_smoke.json

# 完整清单：3 形状 × 5 变化 × 20 种子 × 3 控制器
uv run --locked python scripts/evaluate_hold.py
```

完整结果保存在 `outputs/hold_baselines.json`，包含代码 commit/工作树状态、依赖与资产版本、解析后的任务配置、初始状态匹配信息、回合统计及轨迹。运行输出不入 Git；阶段结果与可分享汇总见 [对照结果](hold-baselines-results.md)。

## 当前已执行检查

48 项测试通过：保留原立方体回归，新增自由几何、对称性、质量/摩擦复现、非法生成的结构化失败、分母、控制器初始化匹配及实际接触摩擦检查。圆柱与球的 Gymnasium 检查器通过，仅保留无穷观察边界的建议警告。材质修正后完整 900 项比较已完成，其中 858 个正式回合、42 项初始化失败记录；逐条件统计保留不同分母。

已生成并观察 `outputs/hold_cylinder.png`、`outputs/hold_sphere.png`；两种形状的默认手动预览各运行 2 秒并正常退出。该启动与渲染验证不代替滑块和 G 键的现场交互验收。

手动滑块与 G 键的现场屏幕交互验收仍待完成。物体和姿态当前仍是工程清单；后续策略训练前需要独立的验证/测试种子与对象参数划分，不能将本清单重复用于宣称未见泛化。
