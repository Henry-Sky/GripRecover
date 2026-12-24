"""GPU tensor formulas checked on CPU against independent NumPy/SB3 references."""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.buffers import RolloutBuffer  # noqa: E402
from stable_baselines3.common.logger import configure  # noqa: E402
from stable_baselines3.common.running_mean_std import RunningMeanStd  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from griprecover.envs.rewards import reorient_reward, reorient_reward_values  # noqa: E402
from griprecover.training.gpu_ppo import (  # noqa: E402
    RunningObservation,
    adapt_learning_rate,
    advantages,
    optimize,
)  # noqa: E402


def test_tensor_reward_matches_scalar_reward():
    weights = dict(
        angular_progress=10.0,
        orientation_error=0.1,
        stable=2.0,
        action_change=0.01,
        failure=200.0,
        success=20.0,
    )
    adaptive = dict(
        near_deg=5.0,
        far_deg=25.0,
        far_progress_gain=50.0,
        far_action_change=0.001,
        near_action_change=0.1,
        target_speed_rad_s=1.0,
        speed_gain=0.5,
        settle_speed_gain=1.0,
    )
    for error in (0.0, 0.04, 0.2, 1.57):
        kwargs = dict(
            progress=0.01,
            error=error,
            action_change=0.2,
            angular_speed=0.5,
            stable=True,
            failed=False,
            success=False,
            dt=0.02,
            weights=weights,
            adaptive=adaptive,
        )
        reference, _ = reorient_reward(**kwargs)
        values = {
            k: torch.tensor(v)
            if k
            in (
                "progress",
                "error",
                "action_change",
                "angular_speed",
                "stable",
                "failed",
                "success",
            )
            else v
            for k, v in kwargs.items()
        }
        result, _ = reorient_reward_values(**values, clip=torch.clamp)
        assert float(result) == pytest.approx(reference, abs=1e-6)


def test_running_normalization_matches_sb3():
    reference = RunningMeanStd(shape=(60,))
    normalizer = SimpleNamespace(
        obs_rms=RunningMeanStd(shape=(60,)), epsilon=1e-8, clip_obs=10.0
    )
    actual = RunningObservation(normalizer, "cpu")
    rng = np.random.default_rng(17)
    for count in (4, 13, 128):
        values = rng.normal(size=(count, 60)).astype(np.float32)
        reference.update(values)
        result = actual.normalize(torch.from_numpy(values), update=True).numpy()
        expected = np.clip(
            (values - reference.mean) / np.sqrt(reference.var + 1e-8), -10, 10
        )
        np.testing.assert_allclose(result, expected, atol=1e-6)
    actual.export(normalizer)
    np.testing.assert_allclose(normalizer.obs_rms.mean, reference.mean, atol=1e-6)
    np.testing.assert_allclose(normalizer.obs_rms.var, reference.var, atol=1e-6)


class DummyTask(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (60,), dtype=np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (20,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        return np.zeros(60, dtype=np.float32), {}


def test_gae_matches_sb3_with_true_terminal_and_timeout_boundary():
    buffer = RolloutBuffer(
        4,
        DummyTask.observation_space,
        DummyTask.action_space,
        gamma=0.999,
        gae_lambda=0.98,
        n_envs=2,
    )
    rng = np.random.default_rng(4)
    rewards = rng.normal(size=(4, 2)).astype(np.float32)
    values = rng.normal(size=(4, 2)).astype(np.float32)
    done = np.array([[False, False], [True, False], [False, True], [False, False]])
    buffer.rewards = rewards.copy()
    buffer.values = values.copy()
    buffer.episode_starts[1:] = done[:-1]
    last = torch.tensor([3.0, 4.0])
    buffer.compute_returns_and_advantage(last, done[-1])
    adv, returns = advantages(
        torch.from_numpy(rewards),
        torch.from_numpy(values),
        torch.from_numpy(done),
        last,
        0.999,
        0.98,
    )
    np.testing.assert_allclose(adv.numpy(), buffer.advantages, atol=1e-6)
    np.testing.assert_allclose(returns.numpy(), buffer.returns, atol=1e-6)


def test_one_tensor_ppo_update_matches_sb3(tmp_path):
    torch.set_num_threads(1)
    cfg = dict(
        n_epochs=1,
        batch_size=8,
        target_kl=0.02,
        clip_range=0.2,
        vf_coef=0.5,
        ent_coef=0.001,
        max_grad_norm=0.5,
    )
    vec = DummyVecEnv([DummyTask, DummyTask])
    original = PPO(
        "MlpPolicy",
        vec,
        n_steps=4,
        use_sde=True,
        learning_rate=0.0001,
        device="cpu",
        **cfg,
    )
    clone = PPO(
        "MlpPolicy",
        vec,
        n_steps=4,
        use_sde=True,
        learning_rate=0.0001,
        device="cpu",
        **cfg,
    )
    clone.policy.load_state_dict(original.policy.state_dict())
    observations = torch.randn(4, 2, 60)
    with torch.no_grad():
        original.policy.reset_noise(8)
        actions, values, logp = original.policy(observations.flatten(0, 1))
    actions = actions.reshape(4, 2, 20)
    values = values.reshape(4, 2)
    logp = logp.reshape(4, 2)
    adv = torch.randn(4, 2)
    returns = values + adv
    b = original.rollout_buffer
    for name, value in (
        ("observations", observations),
        ("actions", actions),
        ("values", values),
        ("log_probs", logp),
        ("advantages", adv),
        ("returns", returns),
    ):
        setattr(b, name, value.numpy().copy())
    b.full = True
    b.pos = 4
    original.set_logger(configure(str(tmp_path), []))
    original.train()
    optimize(clone, (observations, actions, logp, values, adv, returns), cfg)
    for key, value in original.policy.state_dict().items():
        torch.testing.assert_close(
            value, clone.policy.state_dict()[key], atol=2e-5, rtol=2e-5
        )
    vec.close()


def test_standard_gaussian_update_respects_explicit_noise_bounds():
    torch.set_num_threads(1)
    vec = DummyVecEnv([DummyTask])
    model = PPO("MlpPolicy", vec, n_steps=8, batch_size=8, n_epochs=1, use_sde=False)
    observations = torch.randn(8, 1, 60)
    with torch.no_grad():
        actions, values, logp = model.policy(observations.flatten(0, 1))
    values = values.reshape(8, 1)
    adv = torch.randn(8, 1)
    optimize(
        model,
        (
            observations,
            actions.reshape(8, 1, 20),
            logp.reshape(8, 1),
            values,
            adv,
            values + adv,
        ),
        dict(
            n_epochs=1,
            batch_size=8,
            target_kl=0.02,
            clip_range=0.2,
            vf_coef=0.5,
            ent_coef=0.001,
            max_grad_norm=0.5,
            std_bounds=[0.05, 0.35],
        ),
    )
    assert bool((model.policy.log_std.exp() <= 0.350001).all())
    assert bool((model.policy.log_std.exp() >= 0.049999).all())
    vec.close()


def test_adaptive_kl_changes_learning_rate_within_bounds():
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.0003}])
    cfg = {"target": 0.01, "min_lr": 0.00001, "max_lr": 0.0003}
    adapt_learning_rate(optimizer, 0.04, cfg)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0002)
    for _ in range(30):
        adapt_learning_rate(optimizer, 0.04, cfg)
    assert optimizer.param_groups[0]["lr"] == cfg["min_lr"]
    for _ in range(30):
        adapt_learning_rate(optimizer, 0.001, cfg)
    assert optimizer.param_groups[0]["lr"] == cfg["max_lr"]
