"""Validate free-body contact, reset reproducibility and Hold outcome semantics."""

import mujoco
import numpy as np
import pytest
import yaml

from griprecover.envs.hold import DEFAULT_CONFIG, HoldEnv


def test_hold_model_and_observation_contract() -> None:
    env = HoldEnv()
    obs, info = env.reset(seed=0)
    assert (
        env.model.nq == 27
    )  # 20 hinge coordinates plus a free object's 7 coordinates.
    assert env.model.nv == 26
    assert env.model.nu == 20
    assert env.model.neq == 0
    assert env.model.joint("object_free").type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert env.observation_space.contains(obs)
    assert env.action_space.contains(env.reference_action)
    assert info["contact_fingers"] >= 2
    assert not info["contacts"]["floor_contact"]
    assert info["initial_object_penetration_m"] >= -0.001
    np.testing.assert_array_equal(
        env.data.xfrc_applied, np.zeros_like(env.data.xfrc_applied)
    )
    np.testing.assert_array_equal(
        env.data.qfrc_applied, np.zeros_like(env.data.qfrc_applied)
    )
    rotation = env.data.xmat[env.palm_body].reshape(3, 3)
    np.testing.assert_allclose(
        env.data.xpos[env.object_body],
        env.data.xpos[env.palm_body] + rotation @ obs["state"][40:43],
        atol=1e-8,
    )


def test_seeded_reset_is_reproducible() -> None:
    env = HoldEnv()
    first, _ = env.reset(seed=4)
    env.step(env.reference_action)
    second, _ = env.reset(seed=4)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    third, _ = env.reset(seed=5)
    assert not np.array_equal(first["state"], third["state"])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reference_controller_completes_hold(seed: int) -> None:
    env = HoldEnv()
    env.reset(seed=seed)
    for _ in range(400):
        obs, reward, terminated, truncated, info = env.step(env.reference_action)
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        if terminated or truncated:
            break
    assert terminated and not truncated and info["is_success"]
    assert info["stable_duration_s"] >= 3.0
    assert not info["failed"]
    assert not env.data.warning.number.any()
    with pytest.raises(RuntimeError, match="reset"):
        env.step(env.reference_action)


def test_drop_is_failure_not_timeout() -> None:
    env = HoldEnv()
    env.reset(seed=0)
    env.data.qpos[env.object_qpos : env.object_qpos + 3] = [0.4, 0, 0.04]
    _, _, terminated, truncated, info = env.step(env.reference_action)
    assert terminated and not truncated
    assert info["failed"] and not info["is_success"]


def test_time_limit_is_truncation(tmp_path) -> None:
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    config["hold"]["max_episode_s"] = 0.04
    path = tmp_path / "short_hold.yaml"
    path.write_text(yaml.safe_dump(config))
    env = HoldEnv(path)
    env.reset(seed=0)
    env.step(env.reference_action)
    _, _, terminated, truncated, info = env.step(env.reference_action)
    assert not terminated and truncated
    assert not info["is_success"] and not info["failed"]


def test_floor_contacts_are_not_hand_contacts() -> None:
    env = HoldEnv()
    env.reset(seed=0)
    env.data.qpos[env.object_qpos : env.object_qpos + 7] = [0.4, 0, 0.0249, 1, 0, 0, 0]
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)
    contacts = env.contact_reader.read(env.data)
    assert contacts["floor_contact"]
    assert not contacts["mask"].any()
    assert not contacts["normal_force_n"].any()
    assert not contacts["position_palm_m"].any()


def test_orientation_error_is_quaternion_sign_invariant() -> None:
    env = HoldEnv()
    env.reset(seed=0)
    _, before = env._observe()
    env.data.qpos[env.object_qpos + 3 : env.object_qpos + 7] *= -1
    _, after = env._observe()
    assert after["orientation_error_rad"] == pytest.approx(
        before["orientation_error_rad"], abs=1e-7
    )


def test_step_requires_reset() -> None:
    env = HoldEnv()
    with pytest.raises(RuntimeError, match="reset"):
        env.step(env.reference_action)
