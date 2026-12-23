# 圆柱准备抓取改进

目标：减少原对照中圆柱的初始化失败，保持物体、物理参数、至少两根手指接触、稳定窗口及失败门槛不变。原 900 项结果与原始文件保持历史记录。

## 开发与冻结

协议见 `configs/evaluation/cylinder_grasp.yaml`。使用开发种子 0–9，在 nominal、position、combined 三种条件下检查六个候选，共 180 次准备抓取，不使用独立验证种子选择参数。

| 候选 | 开发集合法初始化 / 30 |
| --- | --- |
| 原姿态 | 23 |
| 物体沿掌部 +Z 移 5 mm | 4 |
| 物体沿掌部 +Z 移 10 mm | 24 |
| 非拇指屈曲目标 1.1 rad | 30 |
| 移 5 mm + 屈曲 1.1 rad | 30 |
| 移 10 mm + 屈曲 1.1 rad | 30 |

按合法初始化数选择，并在并列时保留列表中靠前的保守候选。冻结的改动只有四根非拇指的 joint1/joint3/joint4 从 1.0 rad 改为 1.1 rad；拇指、侧摆、物体初始位置和准备时间不变。

当前默认文件为 `configs/grasps/wuji_cylinder.yaml`；修改前文件保存在 `configs/grasps/wuji_cylinder_v1.yaml`。开发完整报告为 `outputs/cylinder_grasp_development.json`，候选配置与每次失败明细一并保留。

## 独立验证协议

冻结后比较原姿态与候选，均使用种子 200–219、五种原有变化条件，每个姿态 100 次尝试。每次先报告初始化是否成功，再用固定关节目标验证正式 Hold；初始化失败继续保留在分母中，不重采样。

```bash
uv run --locked python scripts/refine_cylinder_grasp.py --stage development
uv run --locked python scripts/refine_cylinder_grasp.py --stage validation
```

开发命令不会自动修改默认姿态；当前默认文件是依据已完成的开发选择冻结的。验证报告保存到 `outputs/cylinder_grasp_validation.json`，验证结果如下；未用验证集继续调整参数。

## 独立验证结果

冻结代码：`d71bfb4a483f6a92568404498b48004dce9d135b`，运行开始时工作树干净。两个姿态的同一 seed 使用完全相同的位置、朝向、质量和摩擦采样。没有修改成功门槛，也没有静默重采样。

| 变化 | 原初始化 / 20 | 原保持 / 20 | 新初始化 / 20 | 新保持 / 20 |
| --- | --- | --- | --- | --- |
| nominal | 19 | 19 | 20 | 20 |
| position | 15 | 15 | 20 | 20 |
| orientation | 18 | 17 | 20 | 20 |
| physics | 17 | 17 | 20 | 20 |
| combined | 11 | 9 | 20 | 20 |

合计：原姿态初始化 80/100、正式保持 77/100；新姿态两项均为 100/100。实际执行 180 个正式 Hold 回合，另 20 次原姿态初始化失败保留在分母中。没有观察到数值警告。

这支持在当前工程分布中使用新默认姿态；不证明未见物体泛化或其 Reorient/Rotate 可操作性。旧 900 项记录仍对应旧姿态与旧种子，不替换历史结果。

统计、每次失败和 Reorient 诊断见 [本轮汇总](cylinder-reorient-summary.json)。
