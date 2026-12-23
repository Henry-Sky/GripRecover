"""Keep goal fixing, actor priors and development evaluation explicit and separate."""

import numpy as np
import pytest
import yaml

pytest.importorskip("stable_baselines3", reason="Install the project rl extra")

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from griprecover.envs.reorient import ReorientEnv  # noqa: E402
from griprecover.policies.ppo import PPOObservation  # noqa: E402
from griprecover.robots.wuji import ROOT  # noqa: E402
from griprecover.training.ppo import initialize_actor, train_ppo  # noqa: E402


def test_fixed_training_goal_uses_real_reset_and_keeps_original_goal():
    env = ReorientEnv()
    reference, info = env.reset(seed=0)
    wrapped = PPOObservation(env, reset_seed=0)
    first, first_info = wrapped.reset(seed=17)
    second, second_info = wrapped.reset(seed=18)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[:53], reference["state"])
    assert first_info["target_angle_rad"] == second_info["target_angle_rad"]
    assert first_info["target_angle_rad"] == info["target_angle_rad"]
    assert abs(info["target_angle_rad"]) >= np.deg2rad(15)
    wrapped.close()


def test_actor_prior_changes_only_action_mean_and_preserves_absolute_mapping():
    env = ReorientEnv()
    vector = VecNormalize(DummyVecEnv([lambda: PPOObservation(env)]), norm_reward=False)
    model = PPO("MlpPolicy", vector, n_steps=32, batch_size=16, device="cpu", seed=17)
    log_std = model.policy.log_std.detach().clone()
    for mode, expected in (("zero", np.zeros(20)), ("grasp", env.reference_action)):
        initialize_actor(model, env, mode)
        for obs in (np.zeros(60, dtype=np.float32), np.ones(60, dtype=np.float32)):
            action, _ = model.predict(obs, deterministic=True)
            np.testing.assert_allclose(action, expected, atol=1e-7)
        assert model.policy.log_std.equal(log_std)
    np.testing.assert_allclose(
        env.hand.action_to_targets(action), env.grasp_targets, atol=1e-7
    )
    vector.close()


def test_development_rollouts_do_not_update_training_normalization(tmp_path):
    import json

    cfg = yaml.safe_load((ROOT / "configs/training/ppo_seed0.yaml").read_text())
    cfg["ppo"].update(n_steps=32, batch_size=16, n_epochs=1)
    cfg["development_evaluation"]["every_timesteps"] = 32
    directory = tmp_path / "learning"
    report = train_ppo(cfg, directory, timesteps=32)
    assert [r["timesteps"] for r in report["development_evaluations"]] == [0, 32]
    assert len({r["target_angle_rad"] for r in report["development_evaluations"]}) == 1
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["normalization"]["observation_count"] == pytest.approx(33.0001)
    assert (directory / "checkpoints/step_32/manifest.json").is_file()
