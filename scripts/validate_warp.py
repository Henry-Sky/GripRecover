"""CPU/GPU short-trajectory parity, reset isolation, and actual batched throughput."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from griprecover.backends.warp_reorient import WarpReorientBatch
from griprecover.envs.tasks import make_task
from griprecover.policies.ppo import file_digest
from griprecover.robots.wuji import ROOT
from griprecover.training.runtime import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.cuda.set_device(cfg["device"])
    result = {
        "passed": False,
        "task_config": cfg["task_config"],
        "validated_batch_sizes": [],
        "parity": [],
        "benchmarks": [],
        "source_files": {
            str(path): file_digest(ROOT / path)
            for path in [
                Path("src/griprecover/backends/warp_reorient.py"),
                Path("src/griprecover/training/gpu_ppo.py"),
                Path("src/griprecover/envs/rewards.py"),
                Path("src/griprecover/envs/reorient.py"),
                Path("src/griprecover/envs/reorient_shaping.py"),
                Path("src/griprecover/contacts/interfinger.py"),
                Path("src/griprecover/policies/ppo.py"),
                Path("scripts/train_gpu_reorient.py"),
                Path("scripts/validate_warp.py"),
                Path(cfg["task_config"]),
                Path("configs/tasks/hold.yaml"),
                Path("configs/grasps/wuji_cube.yaml"),
                Path("configs/objects/cube.yaml"),
                Path("configs/robots/wuji_right.yaml"),
                Path("assets/hands/wuji/source.json"),
            ]
        },
        "tolerances": {"joint_rad": 0.02, "position_m": 0.001, "orientation_deg": 2.0},
    }
    try:
        gpu = WarpReorientBatch(
            cfg,
            cfg["reset_bank"],
            4,
            device=cfg["device"],
            contacts=cfg["contacts_per_world"],
            constraints=cfg["constraints_per_world"],
        )
        gpu.reset(
            torch.ones(4, device=cfg["device"], dtype=torch.bool), bank_ids=np.arange(4)
        )
        obs, gi = gpu.observe()
        cpu = [make_task(cfg) for _ in range(4)]
        initial = [e.reset(seed=int(gpu.bank_seeds[i]))[0] for i, e in enumerate(cpu)]
        expected = np.stack(
            [np.concatenate((o["state"], o["target_pose"])) for o in initial]
        )
        np.testing.assert_allclose(obs.cpu().numpy(), expected, atol=2e-5, rtol=1e-5)
        for step in range(20):
            action = np.stack([e.reference_action.copy() for e in cpu])
            action[:, 2] += 0.005 * np.sin(step / 5)
            go, gr, gt, gx, info = gpu.step(
                torch.as_tensor(action, device=cfg["device"]), auto_reset=False
            )
            for index, e in enumerate(cpu):
                co, cr, ct, cx, ci = e.step(action[index])
                state = go[index, :53].cpu().numpy()
                error = {
                    "step": step,
                    "world": index,
                    "joint_rad": float(np.max(np.abs(state[:20] - co["state"][:20]))),
                    "position_m": float(
                        np.linalg.norm(state[40:43] - co["state"][40:43])
                    ),
                    "orientation_deg": math.degrees(
                        2
                        * np.arccos(
                            np.clip(
                                abs(np.dot(state[43:47], co["state"][43:47]))
                                / np.linalg.norm(state[43:47])
                                / np.linalg.norm(co["state"][43:47]),
                                0,
                                1,
                            )
                        )
                    ),
                    "reward_difference": abs(float(gr[index]) - cr),
                    "cpu_fingers": ci["contact_fingers"],
                    "gpu_fingers": int(info["contact_fingers"][index]),
                }
                result["parity"].append(error)
                assert bool(gt[index]) == ct and bool(gx[index]) == cx
                assert (
                    error["joint_rad"] <= 0.02
                    and error["position_m"] <= 0.001
                    and error["orientation_deg"] <= 2
                )
                assert error["cpu_fingers"] == error["gpu_fingers"]
                if "shaping_metrics" in ci:
                    cm = ci["shaping_metrics"]
                    np.testing.assert_allclose(
                        info["interfinger_pair_forces_n"][index].cpu().numpy(),
                        cm["interfinger_pair_forces_n"],
                        atol=0.03,
                        rtol=0.05,
                    )
                    error["tilt_rad_difference"] = abs(
                        float(info["tilt_rad"][index]) - cm["tilt_rad"]
                    )
                    error["collision_excess_force_difference_n"] = abs(
                        float(info["collision_excess_force"][index])
                        - cm["collision_excess_force"]
                    )
                    assert error["tilt_rad_difference"] < 0.002
                    assert error["reward_difference"] < 0.02
                    for key in (
                        "interfinger_collision",
                        "tilt",
                        "tilt_speed",
                        "level_near_goal",
                    ):
                        assert (
                            abs(
                                float(info["reward_terms"][key][index])
                                - ci["reward_terms"][key]
                            )
                            < 0.005
                        )
        before = gpu.views["qpos"].clone()
        gpu.reset(
            torch.tensor([False, True, False, False], device=cfg["device"]),
            bank_ids=[5],
        )
        torch.testing.assert_close(
            gpu.views["qpos"][[0, 2, 3]], before[[0, 2, 3]], rtol=0, atol=0
        )
        result["reset_isolation"] = True
        # Timeout means truncation; it must not be changed into a task failure.
        gpu.elapsed[:] = 399
        _, _, term, trunc, _ = gpu.step(
            gpu.reference_action.expand(4, -1), auto_reset=False
        )
        assert bool(trunc.all()) and not bool(term.any())
        result["timeout_semantics"] = True
        gpu.close()
        for e in cpu:
            e.close()
        del gpu
        torch.cuda.empty_cache()
        for count in (128, cfg["num_envs"]):
            gpu = WarpReorientBatch(
                cfg,
                cfg["reset_bank"],
                count,
                device=cfg["device"],
                contacts=cfg["contacts_per_world"],
                constraints=cfg["constraints_per_world"],
            )
            action = gpu.reference_action.expand(count, -1)
            for _ in range(8):
                gpu.step(action)
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(64):
                gpu.step(action)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            result["benchmarks"].append(
                {
                    "num_envs": count,
                    "transitions": 64 * count,
                    "seconds": seconds,
                    "transitions_per_second": 64 * count / seconds,
                    "scope": "GPU physics, contacts, reward and observations; no PPO updates",
                }
            )
            result["validated_batch_sizes"].append(count)
            write_json(a.output / "progress.json", result)
            gpu.close()
            del gpu
            torch.cuda.empty_cache()
        result["passed"] = True
    finally:
        write_json(a.output / "validation.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "parity"}, indent=2))


if __name__ == "__main__":
    main()
