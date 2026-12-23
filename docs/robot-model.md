# 首个 20-DoF 手模型测试：Wuji 右手

日期：2026-12-22。用户已同意先选择一个简单的 20-DoF 参考手型进行测试。当前使用原版 Wuji Hand 右手，来源路径为 `hand/body/mjcf/right.xml`；不是 Hand 2.x，也不绑定用户未来的真实硬件。

## 模型来源与适配

- 上游：[wuji-technology/wuji-description](https://github.com/wuji-technology/wuji-description)。
- 固定 commit：`21af8a041ede95e8e8c9993db85a2dd7c4646e72`。
- 许可：MIT；原始许可保存在 `third_party/wuji-description/LICENSE`。
- 下载范围：右手 MJCF、26 个 STL 网格与许可，共 28 个文件、2,647,611 字节。
- 来源清单：`assets/hands/wuji/source.json`；每个文件保留上游 Git blob 校验值。下载脚本验证已有文件，重复执行不会重新下载或覆盖不同内容。
- 上游文件保持原样。项目通过 `MjSpec` 将掌部固定在 `[0, 0, 0.15] m`，保留原始朝向，并添加地面和灯光。

选择原因：模型体积小，已有 20 个转动关节和 20 个一一对应的位置执行器，不需要 ROS、模型转换或新全局工具，适合先验证仿真与控制链路。

## 当前控制契约

配置位于 `configs/robots/wuji_right.yaml`，实现位于 `src/griprecover/robots/wuji.py`。

| 项目 | 设置 |
| --- | --- |
| 动作维度 | 20；顺序为 `right_finger1_joint1` 至 `right_finger5_joint4`，配置逐项列出 |
| 动作语义 | `[-1, 1]` 归一化绝对关节位置目标；超出范围截断，非有限值/错误维度拒绝 |
| 映射 | 关节与执行器按名称绑定，验证传动类型与单位 gear；不用全模型 `nq` 推断控制维度 |
| 目标限位 | 取关节物理范围与执行器控制范围的交集，单位 rad |
| 物理步长 | 0.002 s，沿用上游 RK4、控制增益与力限制 |
| 控制子步 | 10；命令更新 50 Hz，物理仿真 500 Hz |
| 初始姿态 | 首个关节 0.1 rad，其余为 0；在各关节/控制限位内 |
| 可视化 | 隐藏重复碰撞网格，显示视觉网格与接触点；不改变实际碰撞参数 |

这些是参考模型的工程测试设置，未通过真机系统辨识。不同关节的局部轴与安装姿态来自上游模型，不能据“每指四个关节”推断其运动学相同。

## 实际验证结果

1. 加载成功：20 个 hinge 关节、20 个位置执行器；无 tendon 和 equality 联动，掌部没有自由关节。
2. 初始姿态无接触；固定手掌在重力仿真期间保持位置不变。
3. 标准重力下执行 40 秒逐关节扫描：每个通道 2 秒平滑小幅运动，共 20,000 个物理步；状态有限，MuJoCo 警告计数均为 0。
4. 分别测试所有 20 个通道：关闭重力，在无接触姿态下只将一个目标增加 0.1 rad，仿真 1 秒；最大目标误差约 `3.14e-7 rad`，其他关节最大位移约 `1.62e-7 rad`。该测试只验证命令映射与名义仿真响应，不代表真实硬件精度，也不代表接触任务中的动力学解耦。
5. 测试共 `27 passed`，包括原有重力/地面接触测试，以及手模型接口、20 通道响应、动作限位、无效动作、固定掌部和 reset 验证；Ruff 检查与格式检查通过。
6. OpenGL 静态渲染成功，已观察完整五指模型；图像为 `outputs/wuji_right.png`。
7. macOS `mjpython` 预览程序运行 45 秒后正常退出（退出码 0），桌面应用清单能发现该进程；桌面自动观测接口超时，尚未完成对交互窗口及运动的屏幕观察验收。

扫描过程中无手部接触，因此本轮没有验证手—物体接触、稳定抓取或失稳恢复。上游自碰撞掩码、碰撞几何与接触质量需在后续物体交互阶段继续检查；当前不能将 P1 全部标记完成。

## 复现命令

在项目根目录执行：

```bash
# 仅缺少资产时联网下载；已有文件则离线校验
uv run --locked python scripts/fetch_hand_assets.py

# 自动测试与完整扫描报告
uv run --locked pytest -q
uv run --locked python scripts/check_hand.py

# macOS 手动预览：展开右侧 Control 并拖动执行器滑块；关闭窗口退出
uv run --locked mjpython scripts/preview.py

# 自动演示：每 2 秒测试一个关节，会覆盖手动输入
uv run --locked mjpython scripts/preview.py --demo

# 可选：只保持初始姿态，10 秒后退出
uv run --locked mjpython scripts/preview.py --static --seconds 10

# 导出静态预览；需要可用的本地图形连接
uv run --locked python scripts/render_hand.py
```

报告保存至 `outputs/wuji_hand_check.json`。运行结果与图像均已被 `.gitignore` 排除。沙箱若无法连接图形服务，渲染会报 `invalid CoreGraphics connection`；实际测试通过允许本地图形连接的执行环境完成，无需安装全局包。

手动控制修正：最初版本每 20 ms 写入自动演示目标（`--static` 则持续写入初始姿态），导致滑块输入被覆盖。现已将默认模式改为保留 `data.ctrl`，先同步滑块输入再步进；自动动作仅在显式 `--demo` 时启用。修改后须重新启动原预览进程。滑块值是目标角度 rad，掌体仍为固定基座。

修正后验证：`28 passed`，新增回归用例直接设置滑块对应的控制值，再连续步进，确认目标保留且关节到达该目标；Ruff 检查与格式检查通过。默认手动模式的 macOS Viewer 启动测试正常退出；实际拖动滑块的屏幕观察仍待确认。

## 后续范围

后续已完成掌心朝上的立方体场景、手—物体接触归属、可复现初始抓取及最小 Gymnasium Hold 环境，详见 [Hold 任务记录](hold-task.md)。圆柱/球、更多姿态、Reorient/Rotate、恢复策略与世界模型继续按落地计划分阶段推进。
