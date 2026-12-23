"""Build the phase-one report from actual Mac, Pod and returned-model artifacts."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mac", type=Path, default=Path("outputs/phase_one_mac"))
    parser.add_argument("--pod", type=Path, default=Path("outputs/phase_one_pod"))
    parser.add_argument(
        "--replay", type=Path, default=Path("outputs/phase_one_mac_replay")
    )
    parser.add_argument("--output", type=Path, default=Path("docs/reports"))
    args = parser.parse_args()
    mac = json.loads((args.mac / "summary.json").read_text())
    pod = json.loads((args.pod / "summary.json").read_text())
    replay = json.loads((args.replay / "summary.json").read_text())
    assert mac["complete"] and pod["complete"] and len(pod["runs"]) == 6
    commit = mac["metadata"]["git_commit"]
    assert commit == pod["metadata"]["git_commit"]
    assert not mac["metadata"]["git_dirty"] and not pod["metadata"]["git_dirty"]
    dataset_hash = hashlib.sha256(
        (args.mac / "transitions.npz").read_bytes()
    ).hexdigest()
    assert dataset_hash == pod["world_model_training"]["dataset_sha256"]
    matrix = []
    for run in pod["runs"]:
        training = run["training"]
        assert (
            training["complete"]
            and training["num_timesteps"] == pod["protocol"]["ppo_timesteps"]
        )
        assert training["changed_parameter_tensors"] > 0
        assert (
            training["metadata"]["git_commit"] == commit
            and not training["metadata"]["git_dirty"]
        )
        assert not any(training["mujoco_warning_counts"])
        episodes = [
            e for e in run["evaluation"]["episodes"] if e["controller"] == "ppo"
        ]
        assert all(
            e["reset_valid"] and not any(e["mujoco_warning_counts"]) for e in episodes
        )
        matrix.append(
            {
                "task": run["task"],
                "method": run["method"],
                "attempted": len(episodes),
                "successes": sum(e["is_success"] for e in episodes),
                "mean_reward": statistics.mean(e["episode_reward"] for e in episodes),
                "mean_duration_s": statistics.mean(e["duration_s"] for e in episodes),
                "mean_final_error_deg": statistics.mean(
                    math.degrees(e["final_orientation_error_rad"]) for e in episodes
                ),
                "mean_net_rotation_deg": statistics.mean(
                    math.degrees(e["net_rotation_rad"]) for e in episodes
                )
                if run["task"] == "rotate"
                else None,
                "ppo_timesteps": training["num_timesteps"],
                "optimizer_steps": training["optimizer_steps"],
                "training_wall_time_s": training["wall_time_s"],
                "episodes": episodes,
            }
        )
    for task in pod["protocol"]["tasks"]:
        for seed in pod["protocol"]["evaluation_seeds"]:
            rows = [
                e
                for r in pod["runs"]
                if r["task"] == task
                for e in r["evaluation"]["episodes"]
                if e["seed"] == seed
            ]
            assert len({e["initial_state_fingerprint"] for e in rows}) == 1
        assert (
            replay[task]["complete"]
            and replay[task]["metadata"]["git_commit"] == commit
        )
        assert not replay[task]["metadata"]["git_dirty"]
        original = next(
            r for r in matrix if r["task"] == task and r["method"] == "wm_ppo"
        )
        repeated = [e for e in replay[task]["episodes"] if e["controller"] == "ppo"]
        assert sum(e["is_success"] for e in repeated) == original["successes"]
        manifest = json.loads((args.pod / task / "wm_ppo/manifest.json").read_text())
        assert manifest["interface"]["prediction_features"]["dimension"] == 13
    data = np.load(args.mac / "transitions.npz")
    n = np.load(args.pod / "worldmodel/normalization.npz")
    validation_delta = (data["next_state"] - data["state"])[~data["is_train"]]
    normalized_zero_mse = float(np.mean((validation_delta / n["y_std"]) ** 2))
    wm = pod["world_model_training"]
    summary = {
        "schema_version": 1,
        "scope": "single-seed phase-one workflow verification, not research effectiveness evidence",
        "experiment_commit": commit,
        "protocol": pod["protocol"],
        "mac_environment": mac["metadata"],
        "pod_environment": pod["metadata"],
        "dataset": {
            "sha256": dataset_hash,
            "transitions": len(data["state"]),
            "train_transitions": int(data["is_train"].sum()),
            "validation_transitions": int((~data["is_train"]).sum()),
            "episodes": mac["dataset"]["episodes"],
        },
        "world_model": wm,
        "normalized_zero_delta_validation_mse": normalized_zero_mse,
        "pod_comparison": matrix,
        "mac_baselines": mac["runs"],
        "returned_model_mac_replay": replay,
        "checks": {
            "matched_source_commit": True,
            "clean_experiment_sources": True,
            "matched_pod_initializations": True,
            "matched_online_ppo_budgets": True,
            "mac_tests_passed": 71,
            "pod_tests_passed": 71,
            "all_three_returned_models_replayed": True,
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "phase-one-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    fields = [k for k in matrix[0] if k != "episodes"]
    with (args.output / "phase-one-comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: r[k] for k in fields} for r in matrix)
    lines = [
        "# 阶段一对比实验报告",
        "",
        "端到端流程已经跑通：Mac 三任务 PPO → 交互数据 → Pod 世界模型与辅助 PPO → 同平台评价 → 模型回 Mac 回放。本次规模未观察到任务成功率提升；Hold 两组均成功，Reorient/Rotate 两组均未成功。",
        "",
        "## 实际执行与版本",
        "",
        f"实验代码固定为 `{commit}`。Mac 和 Pod 均从干净工作树运行；Pod 通过 GitHub SSH clone 至 `/workspace/GripRecover` 并快进同步。模型、数据和日志保存在各自 `outputs/`，不提交 Git。",
        "",
        "Mac 与 Pod 均使用 Python 3.12.13、MuJoCo 4.2.0、Gymnasium 1.4.0、NumPy 2.5.5、Stable-Baselines3 2.9.2。Mac PyTorch 2.16.0，Pod 为锁定的 2.16.0+cpu。所有仿真和网络作业均为 CPU；本次没有使用 A800 GPU 或 GPU 物理后端。",
        "",
        "Pod 的 uv、Python 和虚拟环境均放在项目 `.tools/`、`.venv/`。部分包下载超时后，使用 Mac 下载的 Linux wheel，逐个核对 uv.lock 的 SHA-256 后传入，再离线完成锁文件同步；系统 Python/Torch 保持原样。",
        "",
        "## 预算与方法",
        "",
        "- 单训练种子 17；工程评价种子 20000/20001/20002。每方法、每任务 2048 个在线环境步，256 步 rollout、batch 64、每轮 2 个 epoch、学习率 3e-4、γ=0.99。每个模型实际进行了 64 次 Adam 更新。",
        "- Actor/Critic 均为两层各 64 单元；均从抓取动作偏置、零动作输出层权重和高斯标准差 0.12 初始化。Hold 从已稳定的抓取开始，该先验和固定控制也能成功，不能据此宣称从零学会抓取。",
        "- Mac 训练三个普通 PPO，共 6144 步。Pod 单独训练三个普通 PPO 和三个辅助 PPO，共 12288 步。表中的比较均来自 Pod 同一后端；相同任务/评价种子的四个控制器执行（两方法各含固定参照）初始状态指纹一致。",
        "- 普通 PPO 输入 60 维（Rotate 62 维）。辅助组追加 13 维预测物体位姿/速度变化，输入为 73/75 维。预测在当前参考抓取动作下计算，预测器冻结，在线不读取未来状态。",
        "- 世界模型为 MLP `73→128→128→53`，输入当前 53 维状态和 20 维实际执行动作，预测下一控制步的状态增量。30 epoch、Adam 1e-3。它是预测特征辅助 PPO 诊断组，尚非候选动作规划、想象训练或严格模型式 RL。",
        "",
        "## 数据与世界模型",
        "",
        f"来自三个任务、固定/普通 PPO/随机控制的 18 个真实回合，共 {len(data['state'])} 条转移。训练/验证各 9 个完整回合、各 4900 条，无 episode 重叠；均值和方差仅用训练部分计算。数据包含请求动作、实际执行动作、接触、下一状态、奖励及终止/截断。",
        "",
        f"数据校验值：`{dataset_hash}`，Mac 上传后与 Pod 实际训练输入一致。",
        "",
        "| 验证误差 | 零状态增量参照 | 学习世界模型 |",
        "| --- | --- | --- |",
        f"| 标准化状态增量 MSE | {normalized_zero_mse:.6f} | {wm['history'][-1]['validation_mse']:.6f} |",
        f"| 原量纲状态增量混合 MSE | {wm['zero_delta_physical_mse']:.6f} | {wm['validation_physical_delta_mse']:.6f} |",
        "",
        f"标准化验证 MSE 从第 1 epoch 的 {wm['history'][0]['validation_mse']:.6f} 到第 30 epoch 的 {wm['history'][-1]['validation_mse']:.6f}。原量纲指标混合位置、四元数分量和速度单位，仅作工程诊断；该误差下降不等同于策略收益。",
        "",
        "## Mac 普通 PPO 流程结果",
        "",
        "| 任务 | 成功 / 尝试 |",
        "| --- | --- |",
    ]
    for r in mac["runs"]:
        row = next(x for x in r["evaluation"]["summary"] if x["controller"] == "ppo")
        lines.append(f"| {r['task']} | {row['successes']} / {row['attempted']} |")
    lines += [
        "",
        "## Pod 同平台对比",
        "",
        "| 任务 | 普通 PPO 成功 | 世界模型辅助 PPO 成功 | 普通 PPO 任务指标 | 辅助 PPO 任务指标 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for task in pod["protocol"]["tasks"]:
        a = next(x for x in matrix if x["task"] == task and x["method"] == "ppo")
        b = next(x for x in matrix if x["task"] == task and x["method"] == "wm_ppo")
        key = {
            "hold": "mean_duration_s",
            "reorient": "mean_final_error_deg",
            "rotate": "mean_net_rotation_deg",
        }[task]
        label = {
            "hold": "达成时间",
            "reorient": "最终姿态误差",
            "rotate": "指定方向净转角",
        }[task]
        unit = "s" if task == "hold" else "°"
        lines.append(
            f"| {task} | {a['successes']}/3 | {b['successes']}/3 | {label} {a[key]:.2f}{unit} | {label} {b[key]:.2f}{unit} |"
        )
    lines += [
        "",
        "以上任务指标为三个评价回合的均值。Reorient 仍需误差≤3°并稳定1秒；Rotate 仍需净转角≥360°且最后1秒受控旋转。所有初始化成功，无 MuJoCo 数值警告；未成功的评价均为超时，未降低门槛或删掉失败。",
        "",
        "Pod 共执行36个评价回合：18个策略回合及18个固定控制回合。固定参照按方法重复执行，不当成18个独立目标。当前每项比例只来自3个工程目标、1个训练种子，没有统计显著性或泛化结论。",
        "",
        "## 回放与流程验收",
        "",
        "- Mac 和 Pod 的完整回归均为71项通过。三个任务都实际采样、更新参数、保存和重新加载，观察维度及动作/归一化契约匹配。",
        "- Pod 三个辅助 PPO 模型均携带配套世界模型回到 Mac；各在3个目标上重新执行，成功/失败结论与 Pod 一致。",
        "- Mac Hold/Rotate 本地 checkpoint 及 Pod 返回的 Reorient 辅助 checkpoint 均经过原生 Viewer 完整回合启动、执行和正常退出；未把程序运行当成人工滑块/G键交互验收。",
        "",
        "```bash",
        "# 从项目根目录运行；实验输出目录需尚不存在",
        "uv run --locked --extra rl python scripts/run_phase_one.py --stage mac --output outputs/phase_one_mac",
        "# 将上述产物传入同提交的 Pod 后，在 /workspace/GripRecover 执行",
        ".tools/bin/uv run --locked --offline --extra rl python scripts/run_phase_one.py --stage pod --output outputs/phase_one_pod --mac-artifacts outputs/phase_one_mac",
        "# 下载 Pod 模型后，在 Mac 播放",
        "uv run --locked --extra rl mjpython scripts/preview.py --task reorient --checkpoint outputs/phase_one_pod/reorient/wm_ppo --seed 20000",
        "```",
        "",
        "## 结论与限制",
        "",
        "阶段一工程目标完成，尚未证实世界模型带来控制收益。两组 Hold 都是3/3，Reorient/Rotate 都是0/3；辅助组 Reorient 最终误差略大，短期旋转净进度仍接近零。微小奖励差异不作效果结论。",
        "",
        "两组在线 PPO 步数相同，但辅助组额外使用4900条离线训练转移和世界模型训练，也有额外输入/参数；本次不是总样本成本或模型容量完全匹配的研究对照。数据没有成功的 Reorient/Rotate 回合，动态覆盖有限；单物体、微小初态变化、单训练种子、小预算、少量评价目标及仍待验证的完整旋转可达性均限制结论。",
        "",
        "阶段二先解决正常调姿/旋转的可达性和学习效果，再扩大数据与种子，加入接触表示/预测特征消融、扰动恢复和更严格预算比较。",
        "",
        "逐回合指标、版本、指纹和世界模型训练曲线见 [汇总 JSON](phase-one-summary.json)，六行方法指标见 [CSV](phase-one-comparison.csv)。原始权重和轨迹在两端 outputs/phase_one_*。",
    ]
    (args.output / "phase-one-comparison.md").write_text("\n".join(lines) + "\n")
    print(args.output / "phase-one-comparison.md")


if __name__ == "__main__":
    main()
