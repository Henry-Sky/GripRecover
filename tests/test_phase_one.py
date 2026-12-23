"""Task and learned-model integration checks, separate from policy performance."""

import json
import shutil

import mujoco
import numpy as np
import pytest
import yaml

from griprecover.envs.rotate import RotateEnv, twist_angle, wrap_angle
from griprecover.envs.tasks import make_task
from griprecover.robots.wuji import ROOT


def test_signed_rotation_unwrap_and_quaternion_sign():
    axis = np.array([1.0, 0, 0])
    previous = total = 0.0
    for angle in np.linspace(0, 2 * np.pi, 101):
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, axis, angle)
        current = twist_angle(q, axis)
        assert twist_angle(-q, axis) == pytest.approx(current)
        total += wrap_angle(current - previous)
        previous = current
    assert total == pytest.approx(2 * np.pi)
    # A full reverse rotation pays back all accumulated progress.
    for angle in np.linspace(2 * np.pi, 0, 101):
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, axis, angle)
        current = twist_angle(q, axis)
        total += wrap_angle(current - previous)
        previous = current
    assert total == pytest.approx(0, abs=1e-12)


def test_rotate_reset_and_static_control_do_not_get_hold_success():
    env = RotateEnv()
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    first = obs["rotation_goal"].copy()
    for _ in range(151):
        obs, _, terminated, truncated, info = env.step(env.reference_action)
        assert not info["is_success"]
        if terminated or truncated:
            break
    obs, _ = env.reset(seed=0)
    np.testing.assert_array_equal(obs["rotation_goal"], first)
    assert env.unwrapped_angle == 0
    env.close()


@pytest.mark.parametrize("task,size", [("hold", 60), ("reorient", 60), ("rotate", 62)])
def test_task_policy_shapes(task, size):
    pytest.importorskip("stable_baselines3")
    from griprecover.policies.ppo import PPOObservation

    cfg = {
        "task": task,
        "task_config": f"configs/tasks/{task}.yaml",
        "variation": "nominal",
    }
    env = PPOObservation(make_task(cfg))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (size,) and env.observation_space.contains(obs)
    env.close()


def test_world_model_training_and_portable_augmented_checkpoint(tmp_path):
    pytest.importorskip("stable_baselines3")
    from griprecover.policies.ppo import FrozenPPOPolicy
    from griprecover.training.ppo import train_ppo
    from griprecover.worldmodels.mlp import train_world_model

    rng = np.random.default_rng(8)
    states = rng.normal(size=(80, 53)).astype(np.float32)
    actions = rng.uniform(-1, 1, (80, 20)).astype(np.float32)
    following = states.copy()
    following[:, :20] += 0.01 * actions
    ids = np.repeat(np.arange(4), 20)
    dataset = tmp_path / "data.npz"
    np.savez(
        dataset,
        state=states,
        action=actions,
        next_state=following,
        episode_id=ids,
        is_train=ids < 3,
    )
    wm = tmp_path / "wm"
    report = train_world_model(dataset, wm, epochs=3)
    assert report["complete"]
    assert not set(report["train_episode_ids"]) & set(report["validation_episode_ids"])
    cfg = yaml.safe_load((ROOT / "configs/training/ppo_smoke.yaml").read_text())
    cfg.update(task="hold", task_config="configs/tasks/hold.yaml", world_model=str(wm))
    cfg["ppo"].update(n_steps=32, batch_size=16, n_epochs=1)
    bundle = tmp_path / "bundle"
    train_ppo(cfg, bundle, timesteps=32)
    shutil.rmtree(wm)
    env = make_task(cfg)
    obs, _ = env.reset(seed=0)
    policy = FrozenPPOPolicy(bundle, env)
    assert policy.model.observation_space.shape == (73,)
    assert np.isfinite(policy.action(obs)).all()
    assert (
        json.loads((bundle / "manifest.json").read_text())["interface"][
            "prediction_features"
        ]["dimension"]
        == 13
    )
    env.close()
