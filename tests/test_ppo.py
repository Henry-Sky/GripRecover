"""Optional RL tests: real updates, optimizer continuation and frozen inference."""

import json

import numpy as np
import pytest
import yaml

pytest.importorskip("stable_baselines3", reason="Install the project rl extra")

from griprecover.envs.reorient import ReorientEnv  # noqa: E402
from griprecover.evaluation.ppo import evaluate_ppo  # noqa: E402
from griprecover.policies.ppo import (  # noqa: E402
    FrozenPPOPolicy,
    policy_observation,
)
from griprecover.robots.wuji import ROOT  # noqa: E402
from griprecover.training.ppo import train_ppo  # noqa: E402


def small_config():
    cfg = yaml.safe_load((ROOT / "configs/training/ppo_smoke.yaml").read_text())
    cfg["ppo"].update(n_steps=32, batch_size=16, n_epochs=1)
    cfg["total_timesteps"] = 64
    return cfg


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    directory = tmp_path_factory.mktemp("ppo") / "initial"
    cfg = small_config()
    report = train_ppo(cfg, directory)
    assert report["complete"] and report["changed_parameter_tensors"] > 0
    assert report["num_timesteps"] == 64 and report["optimizer_steps"] == 4
    return directory, cfg


def test_ppo_observation_excludes_contact_features():
    env = ReorientEnv()
    obs, _ = env.reset(seed=17)
    vector = policy_observation(obs)
    assert vector.shape == (60,) and vector.dtype == np.float32
    np.testing.assert_array_equal(vector[:53], obs["state"])
    np.testing.assert_array_equal(vector[53:], obs["target_pose"])
    for key in ("contact_mask", "normal_force", "contact_position"):
        obs[key][:] = 17
    np.testing.assert_array_equal(policy_observation(obs), vector)
    env.close()


def test_checkpoint_inference_is_frozen_and_reproducible(bundle):
    directory, _ = bundle
    env = ReorientEnv()
    obs, _ = env.reset(seed=4000)
    first = FrozenPPOPolicy(directory, env)
    count = first.normalizer.obs_rms.count
    mean = first.normalizer.obs_rms.mean.copy()
    action = first.action(obs)
    for _ in range(3):
        np.testing.assert_array_equal(first.action(obs), action)
    second = FrozenPPOPolicy(directory, env)
    np.testing.assert_array_equal(second.action(obs), action)
    assert first.normalizer.obs_rms.count == count
    np.testing.assert_array_equal(first.normalizer.obs_rms.mean, mean)
    assert np.all(np.abs(action) <= 1)
    # SB3 saved and restored Adam's state, not only network weights.
    assert first.model.policy.optimizer.state_dict()["state"]
    env.config["hold"]["orientation_tolerance_rad"] += 0.01
    with pytest.raises(ValueError, match="interface"):
        FrozenPPOPolicy(directory, env)
    env.close()


def test_resume_continues_counters_optimizer_and_normalization(bundle, tmp_path):
    directory, cfg = bundle
    before = json.loads((directory / "manifest.json").read_text())
    report = train_ppo(cfg, tmp_path / "continued", timesteps=32, resume=directory)
    after = json.loads((tmp_path / "continued/manifest.json").read_text())
    assert report["previous_timesteps"] == 64 and report["num_timesteps"] == 96
    assert report["previous_optimizer_steps"] == 4 and report["optimizer_steps"] == 6
    assert (
        after["normalization"]["observation_count"]
        > before["normalization"]["observation_count"]
    )
    # The source checkpoint stays immutable.
    assert json.loads((directory / "manifest.json").read_text()) == before


def test_evaluation_matches_initial_states_and_keeps_frozen_statistics(
    bundle, tmp_path
):
    directory, _ = bundle
    config = {
        "schema_version": 1,
        "controllers": ["fixed", "ppo"],
        "seeds": [4000],
        "deterministic": True,
    }
    report = evaluate_ppo(directory, config, tmp_path / "evaluation.json")
    assert report["complete"] and len(report["episodes"]) == 2
    first, second = report["episodes"]
    assert first["initial_state_fingerprint"] == second["initial_state_fingerprint"]
    assert first["target_angle_rad"] == second["target_angle_rad"]
    assert all(row["attempted"] == 1 for row in report["summary"])


def test_incomplete_rollout_budget_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="complete single-env rollouts"):
        train_ppo(small_config(), tmp_path / "invalid", timesteps=33)
    assert not (tmp_path / "invalid").exists()
