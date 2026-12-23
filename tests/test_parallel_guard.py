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
