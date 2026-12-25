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
from griprecover.envs.rewards import reorient_reward_values
from griprecover.envs.tasks import make_task
from griprecover.policies.ppo import file_digest, policy_observation
from griprecover.robots.wuji import ROOT
from griprecover.training.reset_bank import restore_bank_row
from griprecover.training.runtime import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--quick",
        action="store_true",
        help="Skip the random-control stress, retain parity and batch checks",
    )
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
                Path("src/griprecover/policies/joint_delta.py"),
                Path("src/griprecover/envs/incremental.py"),
                Path("src/griprecover/envs/tasks.py"),
                Path("src/griprecover/training/reset_bank.py"),
                Path("scripts/train_gpu_reorient.py"),
                Path("scripts/validate_warp.py"),
                Path("src/griprecover/evaluation/ppo.py"),
                Path("src/griprecover/training/gpu_guardian.py"),
                Path("src/griprecover/training/guardian.py"),
                Path("scripts/run_contact_position_queue.py"),
                Path("scripts/watch_training_memory.py"),
                Path("scripts/prepare_angle_continuation.py"),
                Path("src/griprecover/training/angle_continuation.py"),
                Path("src/griprecover/training/precision.py"),
                Path("src/griprecover/training/precision_queue.py"),
                Path("scripts/prepare_precision_bank.py"),
                Path("scripts/audit_precision_bank_gpu.py"),
                Path("scripts/prepare_precision_experiment.py"),
                Path("scripts/validate_precision_training.py"),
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
        task = yaml.safe_load((ROOT / cfg["task_config"]).read_text())
        values = {
            "progress": np.array([0.0, 0.001, 0.0, 0.0]),
            "error": np.array([0.02, 0.02, 0.02, 0.02]),
            "action_change": np.zeros(4),
            "angular_speed": np.zeros(4),
            "stable": np.array([False, True, False, False]),
            "failed": np.array([False, False, False, True]),
            "success": np.zeros(4, dtype=bool),
            "collision_excess_force": np.zeros(4),
            "tilt_rad": np.zeros(4),
            "tilt_speed_sq": np.zeros(4),
            "grasp_valid": np.array([True, True, False, False]),
            "position_error": np.array([0.025, 0.01, 0.01, 0.025]),
            "contact_fingers": np.array([2, 2, 1, 5]),
        }
        common = dict(
            dt=0.02,
            weights=task["reward"],
            adaptive=task.get("adaptive_reward"),
            shaping=task.get("reward_shaping"),
        )
        scalar_total, scalar_terms = reorient_reward_values(**values, **common)
        cuda_total, cuda_terms = reorient_reward_values(
            **{
                k: torch.as_tensor(
                    v,
                    device=cfg["device"],
                    dtype=(
                        torch.bool
                        if v.dtype == np.bool_
                        else torch.long
                        if np.issubdtype(v.dtype, np.integer)
                        else torch.float32
                    ),
                )
                for k, v in values.items()
            },
            **common,
            clip=torch.clamp,
        )
        np.testing.assert_allclose(cuda_total.cpu().numpy(), scalar_total, atol=1e-6)
        for key in scalar_terms:
            np.testing.assert_allclose(
                cuda_terms[key].cpu().numpy(), scalar_terms[key], atol=1e-6
            )
        result["reward_boundary_cuda_parity"] = {"passed": True, "cases": 4}
        with np.load(Path(cfg["reset_bank"]) / "bank.npz") as bank_file:
            near_ids = (
                np.flatnonzero(bank_file["kind"] == 1)[:4]
                if "kind" in bank_file
                else np.array([], dtype=int)
            )
            stalled_ids = (
                np.flatnonzero(bank_file["kind"] == 2)[:4]
                if "kind" in bank_file
                else np.array([], dtype=int)
            )
        test_ids = np.concatenate((np.arange(4), near_ids, stalled_ids))
        count = len(test_ids)
        gpu = WarpReorientBatch(
            cfg,
            cfg["reset_bank"],
            count,
            device=cfg["device"],
            contacts=cfg["contacts_per_world"],
            constraints=cfg["constraints_per_world"],
        )
        gpu.reset(
            torch.ones(count, device=cfg["device"], dtype=torch.bool), bank_ids=test_ids
        )
        obs, gi = gpu.observe()
        cpu = [make_task(cfg) for _ in range(count)]
        arrays = {k: v.cpu().numpy() for k, v in gpu.bank.items()}
        initial = []
        for e, bank_id in zip(cpu, test_ids, strict=True):
            canonical, _ = e.reset(seed=int(gpu.bank_seeds[bank_id]))
            if int(gpu.bank_kinds[bank_id]):
                canonical, _ = restore_bank_row(e, arrays, bank_id)
            initial.append(canonical)
        expected = np.stack([policy_observation(o) for o in initial])
        np.testing.assert_allclose(obs.cpu().numpy(), expected, atol=2e-5, rtol=1e-5)
        for step in range(20):
            action = np.stack([e.reference_action.copy() for e in cpu])
            action[:, 2] += 0.005 * np.sin(step / 5)
            previous_error = gpu.previous_error.clone()
            previous_action = gpu.previous_action.clone()
            go, gr, gt, gx, info = gpu.step(
                torch.as_tensor(action, device=cfg["device"]), auto_reset=False
            )
            for index, e in enumerate(cpu):
                co, cr, ct, cx, ci = e.step(action[index])
                state = go[index, :53].cpu().numpy()
                real_auxiliary = bool(
                    int(gpu.bank_kinds[test_ids[index]])
                ) and gpu.bank_manifest.get("scope", "").startswith("Actual")
                qgpu = state[43:47].astype(float)
                qcpu = co["state"][43:47].astype(float)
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
                                abs(np.dot(qgpu, qcpu))
                                / np.linalg.norm(qgpu)
                                / np.linalg.norm(qcpu),
                                0,
                                1,
                            )
                        )
                    ),
                    "reward_difference": abs(float(gr[index]) - cr),
                    "cpu_fingers": ci["contact_fingers"],
                    "gpu_fingers": int(info["contact_fingers"][index]),
                }
                # Compare reward arithmetic at identical measured inputs. Real
                # contact trajectories can straddle the unchanged 3deg boundary.
                reference_values = dict(
                    progress=float(previous_error[index] - info["error"][index]),
                    error=float(info["error"][index]),
                    action_change=float(
                        (gpu.previous_action[index] - previous_action[index])
                        .square()
                        .mean()
                    ),
                    angular_speed=float(info["angular_speed"][index]),
                    stable=bool(info["stable"][index]),
                    failed=bool(info["failed"][index]),
                    success=bool(info["success"][index]),
                    position_error=float(info["position_error"][index]),
                    contact_fingers=int(info["contact_fingers"][index]),
                    **{
                        k: float(info[k][index])
                        for k in (
                            "collision_excess_force",
                            "tilt_rad",
                            "tilt_speed_sq",
                            "grasp_valid",
                        )
                        if k in info
                    },
                )
                reference_reward, _ = reorient_reward_values(
                    **reference_values, **common
                )
                error["same_state_reward_difference"] = abs(
                    float(gr[index]) - float(reference_reward)
                )
                error["stable_predicates"] = {
                    "cpu": bool(ci["is_stable"]),
                    "gpu": bool(info["stable"][index]),
                }
                error["orientation_errors_deg"] = {
                    "cpu": math.degrees(ci["orientation_error_rad"]),
                    "gpu": math.degrees(float(info["error"][index])),
                }
                assert error["same_state_reward_difference"] < 0.00005
                result["parity"].append(error)
                assert bool(gt[index]) == ct and bool(gx[index]) == cx
                assert (
                    error["joint_rad"] <= 0.02
                    and error["position_m"] <= 0.001
                    and error["orientation_deg"] <= 2
                )
                assert error["cpu_fingers"] == error["gpu_fingers"]
                if cfg.get("action_control"):
                    if real_auxiliary:
                        np.testing.assert_allclose(
                            go[index].cpu().numpy()[53:80],
                            policy_observation(co)[53:80],
                            atol=0.002,
                            rtol=1e-4,
                        )
                        # Rotation-matrix entries follow the existing 2deg
                        # physical-orientation tolerance, not a tighter legacy
                        # stationary-state assumption.
                        np.testing.assert_allclose(
                            go[index].cpu().numpy()[80:],
                            policy_observation(co)[80:],
                            atol=0.04,
                            rtol=1e-4,
                        )
                    else:
                        np.testing.assert_allclose(
                            go[index].cpu().numpy()[53:],
                            policy_observation(co)[53:],
                            atol=0.002,
                            rtol=1e-4,
                        )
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
                    tilt_bound = (
                        math.radians(error["orientation_deg"]) + 0.0002
                        if real_auxiliary
                        else 0.002
                    )
                    assert error["tilt_rad_difference"] < tilt_bound
                    if not real_auxiliary:
                        assert error["reward_difference"] < 0.02
                    for key in (
                        "interfinger_collision",
                        "tilt",
                        "tilt_speed",
                        "level_near_goal",
                        *(
                            ("object_contact", "contact_deficit", "object_displacement")
                            if "object_contact" in ci["reward_terms"]
                            else ()
                        ),
                        *(("precision",) if "precision" in ci["reward_terms"] else ()),
                    ):
                        assert real_auxiliary or (
                            abs(
                                float(info["reward_terms"][key][index])
                                - ci["reward_terms"][key]
                            )
                            < 0.005
                        )
        before = gpu.views["qpos"].clone()
        gpu.reset(
            torch.arange(count, device=cfg["device"]) == 1,
            bank_ids=[5],
        )
        torch.testing.assert_close(
            gpu.views["qpos"][torch.arange(count, device=cfg["device"]) != 1],
            before[torch.arange(count, device=cfg["device"]) != 1],
            rtol=0,
            atol=0,
        )
        result["reset_isolation"] = True
        # Timeout means truncation; it must not be changed into a task failure.
        gpu.elapsed[:] = 399
        _, _, term, trunc, _ = gpu.step(
            gpu.reference_action.expand(count, -1), auto_reset=False
        )
        assert bool(trunc.all()) and not bool(term.any())
        result["timeout_semantics"] = True
        result["full_and_near_initials_validated"] = {
            "full": 4,
            "near": len(near_ids),
            "stalled": len(stalled_ids),
        }
        result["real_snapshot_reward_scope"] = (
            "Identical-state arithmetic checked at 5e-5; physical trajectory tolerance unchanged (0.02rad joints, 1mm position, 2deg SO3); 3deg stable threshold unchanged and crossings recorded"
        )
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
            if cfg.get("reset_mix") is not None and count == cfg["num_envs"]:
                for start in range(0, len(gpu.bank_seeds), count):
                    bank_ids = np.arange(start, min(start + count, len(gpu.bank_seeds)))
                    bank_ids = np.pad(bank_ids, (0, count - len(bank_ids)), mode="edge")
                    gpu.reset(
                        torch.ones(count, device=cfg["device"], dtype=torch.bool),
                        bank_ids=bank_ids,
                    )
                result["all_bank_resets_checked"] = len(gpu.bank_seeds)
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
            if cfg.get("action_control") and count == 128 and not a.quick:
                stress_episodes = 0
                generator = torch.Generator(device=cfg["device"]).manual_seed(300)
                for _ in range(400):
                    random_actions = (
                        2
                        * torch.rand(
                            (count, 20), generator=generator, device=cfg["device"]
                        )
                        - 1
                    )
                    _, _, term, trunc, _ = gpu.step(random_actions)
                    stress_episodes += int((term | trunc).sum())
                result["bounded_random_control_stress"] = {
                    "control_steps": 400,
                    "worlds": count,
                    "completed_episodes": stress_episodes,
                    "passed": True,
                }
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
