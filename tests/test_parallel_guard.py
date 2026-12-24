"""Multiprocess correctness and bounded supervision, without large local jobs."""

import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pytest
import yaml

pytest.importorskip("stable_baselines3")

from griprecover.envs.tasks import make_task  # noqa: E402
from griprecover.policies.ppo import FrozenPPOPolicy  # noqa: E402
from griprecover.robots.wuji import ROOT  # noqa: E402
from griprecover.training.guardian import (  # noqa: E402
    choose_parallelism,
    latest_checkpoint,
    process_identity,
    same_process,
    terminate_group,
    valid_checkpoint,
)
from griprecover.training.ppo import train_ppo  # noqa: E402


def test_parallel_training_global_budget_checkpoint_resume_and_single_env_replay(
    tmp_path,
):
    cfg = yaml.safe_load((ROOT / "configs/training/ppo_smoke.yaml").read_text())
    cfg.update(num_envs=2, total_timesteps=32, checkpoint_every_timesteps=16)
    cfg["ppo"].update(n_steps=8, batch_size=16, n_epochs=1)
    first = tmp_path / "attempt_1"
    result = train_ppo(cfg, first)
    assert result["num_timesteps"] == 32 and result["rollout_size"] == 16
    assert result["num_envs"] == 2 and result["optimizer_steps"] == 2
    assert len(list(first.glob("episodes_worker_*.monitor.csv"))) == 2
    checkpoint = latest_checkpoint(tmp_path)
    assert checkpoint == first / "checkpoints/step_32"
    assert valid_checkpoint(checkpoint)
    resumed = train_ppo(cfg, tmp_path / "attempt_2", timesteps=16, resume=checkpoint)
    assert resumed["previous_timesteps"] == 32 and resumed["num_timesteps"] == 48
    assert resumed["previous_optimizer_steps"] == 2 and resumed["optimizer_steps"] == 3
    progress = json.loads((tmp_path / "attempt_2/progress.json").read_text())
    assert progress["state"] == "completed" and progress["timesteps"] == 48
    env = make_task(cfg)
    obs, _ = env.reset(seed=0)
    policy = FrozenPPOPolicy(tmp_path / "attempt_2", env)
    assert np.isfinite(policy.action(obs)).all()
    env.close()
    (checkpoint / "model.zip").write_bytes(b"interrupted write")
    assert not valid_checkpoint(checkpoint)


def test_parallel_budget_counts_all_environments(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs/training/ppo_smoke.yaml").read_text())
    cfg.update(num_envs=2)
    cfg["ppo"].update(n_steps=32, batch_size=16)
    with pytest.raises(ValueError, match="vector rollouts"):
        train_ppo(cfg, tmp_path / "bad", timesteps=32)
    assert not (tmp_path / "bad").exists()


def test_gpu_bundle_cannot_accidentally_spawn_cpu_workers(tmp_path):
    cfg = {"backend": "mujoco_warp", "num_envs": 512}
    with pytest.raises(ValueError, match="GPU training entry"):
        train_ppo(cfg, tmp_path / "bad_gpu")
    assert not (tmp_path / "bad_gpu").exists()


def test_sde_warm_start_preserves_mean_then_trains_and_resumes(tmp_path):
    import torch
    from stable_baselines3 import PPO

    cfg = yaml.safe_load((ROOT / "configs/training/ppo_smoke.yaml").read_text())
    cfg.update(total_timesteps=32, checkpoint_every_timesteps=16)
    cfg["ppo"].update(n_steps=16, batch_size=16, n_epochs=1)
    source = tmp_path / "source"
    train_ppo(cfg, source)
    cfg.update(
        warm_start=str(source),
        development_evaluation={"seed": 0, "every_timesteps": 16},
        task_config="configs/tasks/reorient90.yaml",
        allow_goal_range_transfer=True,
        allow_reward_transfer=True,
    )
    cfg["ppo"].update(use_sde=True, sde_sample_freq=8, gamma=0.999)
    run = tmp_path / "continued"
    result = train_ppo(cfg, run)
    assert result["warm_start"]["previous_steps"] == 32
    assert result["previous_timesteps"] == 0
    assert result["previous_optimizer_steps"] == 0
    old = PPO.load(source / "model.zip", device="cpu")
    initial = PPO.load(run / "checkpoints/step_0/model.zip", device="cpu")
    for name, value in old.policy.state_dict().items():
        if name != "log_std":
            assert torch.equal(value, initial.policy.state_dict()[name])
    assert initial.use_sde and initial.policy.log_std.ndim == 2
    resumed = train_ppo(cfg, tmp_path / "resumed", timesteps=16, resume=run)
    assert resumed["previous_timesteps"] == 32 and resumed["num_timesteps"] == 48
    assert resumed["previous_optimizer_steps"] == result["optimizer_steps"]


def test_benchmark_selection_uses_measured_throughput_and_avoids_extra_processes():
    assert (
        choose_parallelism(
            [
                {"complete": True, "num_envs": 32, "transitions_per_second": 100},
                {"complete": True, "num_envs": 64, "transitions_per_second": 104},
                {"complete": False, "num_envs": 128},
            ]
        )
        == 32
    )
    with pytest.raises(RuntimeError, match="No parallel benchmark"):
        choose_parallelism([])


@pytest.mark.skipif(platform.system() != "Linux", reason="Pod Linux /proc identity")
def test_guard_stops_only_owned_process_identity():
    child = subprocess.Popen(
        [sys.executable, "-c", "import time;time.sleep(30)"], start_new_session=True
    )
    try:
        identity = process_identity(child.pid)
        assert same_process(identity)
        wrong = {**identity, "start_ticks": "-1"}
        terminate_group(wrong, grace=0.01)
        assert child.poll() is None
        assert os.getpgid(child.pid) == child.pid
        terminate_group(identity, grace=0.01)
        assert child.wait(timeout=3) != 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


@pytest.mark.skipif(platform.system() != "Linux", reason="Pod Linux /proc identity")
def test_guard_cleans_worker_after_trainer_leader_exits(tmp_path):
    pid_file = tmp_path / "worker_pid"
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess,sys,time; "
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']); "
            "open(sys.argv[1],'w').write(str(p.pid));time.sleep(30)",
            str(pid_file),
        ],
        cwd=ROOT,
        start_new_session=True,
    )
    identity = process_identity(child.pid)
    try:
        for _ in range(100):
            if pid_file.exists() and pid_file.read_text():
                break
            time.sleep(0.02)
        worker = int(pid_file.read_text())
        child.kill()
        child.wait(timeout=3)
        assert not same_process(identity)
        terminate_group(identity, grace=0.01)
        for _ in range(100):
            stat = __import__("pathlib").Path(f"/proc/{worker}/stat")
            if (
                not stat.exists()
                or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
            ):
                break
            time.sleep(0.02)
        else:
            pytest.fail("Orphan sampling worker survived cleanup")
    finally:
        terminate_group(identity, grace=0.01)
        child.wait(timeout=3)
