"""Geometry, collision identity and reward-transfer boundaries for shaping v1."""

from copy import deepcopy

import mujoco
import numpy as np
import pytest
import yaml

from griprecover.contacts.interfinger import interfinger_forces, pair_index
from griprecover.envs.reorient import ReorientEnv
from griprecover.envs.reorient_shaping import tilt_cosine, tilt_speed_squared
from griprecover.envs.rewards import reorient_reward, reorient_reward_values
from griprecover.robots.wuji import ROOT


def test_yaw_is_free_but_roll_is_tilt_and_quaternion_sign_is_irrelevant():
    up = [0.0, 0.0, 1.0]
    target = np.array([1.0, 0.0, 0.0, 0.0])
    yaw = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    roll = np.array([np.cos(np.pi / 12), np.sin(np.pi / 12), 0.0, 0.0])
    assert tilt_cosine(yaw, target, up) == pytest.approx(1)
    assert tilt_cosine(-yaw, -target, up) == pytest.approx(1)
    assert np.arccos(tilt_cosine(roll, target, up)) == pytest.approx(np.pi / 6)
    assert tilt_speed_squared(np.array([0.0, 0.0, 2.0]), up) == pytest.approx(0)
    assert tilt_speed_squared(np.array([2.0, 0.0, 2.0]), up) == pytest.approx(4)
    # The physical goal can start tilted; it must still receive zero tilt cost.
    assert tilt_cosine(roll, roll, up) == pytest.approx(1)


def test_collision_force_ignores_same_finger_palm_and_object():
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body pos="0 0 0"><freejoint/><geom type="sphere" size=".01" mass=".1"/></body>
      <body pos=".019 0 0"><freejoint/><geom type="sphere" size=".01" mass=".1"/></body>
    </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    direct = np.zeros(6)
    mujoco.mj_contactForce(model, data, 0, direct)
    assert direct[0] > 0.01
    forces = interfinger_forces(model, data, np.array([0, 1]), 0.01)
    assert forces[0] == pytest.approx(direct[0])
    assert np.count_nonzero(forces) == 1
    for regions in ([0, 0], [0, 5], [0, -1]):
        assert not interfinger_forces(model, data, np.array(regions), 0.01).any()
    assert {pair_index(a, b) for a in range(5) for b in range(a + 1, 5)} == set(
        range(10)
    )


def test_shaping_is_bounded_and_cannot_reward_stationary_wrong_goal():
    cfg = yaml.safe_load(
        (ROOT / "configs/tasks/reorient90_shaping_v1.yaml").read_text()
    )
    shaping = cfg["reward_shaping"]
    kwargs = dict(
        progress=0.0,
        error=np.pi / 2,
        action_change=0.0,
        angular_speed=0.0,
        stable=False,
        failed=False,
        success=False,
        dt=0.02,
        weights=cfg["reward"],
        adaptive=cfg["adaptive_reward"],
    )
    baseline, _ = reorient_reward(**kwargs)
    shaped, terms = reorient_reward(**kwargs, shaping=shaping, grasp_valid=True)
    assert shaped == baseline and terms["level_near_goal"] == 0
    _, terms = reorient_reward(
        **kwargs,
        shaping=shaping,
        collision_excess_force=100.0,
        tilt_rad=np.pi / 2,
        tilt_speed_sq=100.0,
    )
    assert terms["interfinger_collision"] == -0.1
    assert terms["tilt"] == -0.05 and terms["tilt_speed"] == -0.02
    kwargs["error"] = 0.02
    _, terms = reorient_reward(**kwargs, shaping=shaping, grasp_valid=True)
    assert terms["level_near_goal"] == 0.05
    kwargs["failed"] = True
    _, terms = reorient_reward(**kwargs, shaping=shaping, grasp_valid=True)
    assert terms["level_near_goal"] == 0


def test_new_reward_keeps_physics_and_task_success_contract():
    old = ReorientEnv(ROOT / "configs/tasks/reorient90.yaml")
    new = ReorientEnv(ROOT / "configs/tasks/reorient90_shaping_v1.yaml")
    try:
        a, _ = old.reset(seed=0)
        b, _ = new.reset(seed=0)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        for _ in range(20):
            a, ra, ta, xa, _ = old.step(old.reference_action)
            b, rb, tb, xb, info = new.step(new.reference_action)
            np.testing.assert_array_equal(a["state"], b["state"])
            assert (ta, xa) == (tb, xb)
            assert rb == pytest.approx(
                ra
                + sum(
                    info["reward_terms"][k]
                    for k in (
                        "interfinger_collision",
                        "tilt",
                        "tilt_speed",
                        "level_near_goal",
                    )
                )
            )
    finally:
        old.close()
        new.close()


def test_tensor_shaping_matches_scalar():
    torch = pytest.importorskip("torch")
    cfg = yaml.safe_load(
        (ROOT / "configs/tasks/reorient90_shaping_v1.yaml").read_text()
    )
    values = dict(
        progress=0.01,
        error=0.03,
        action_change=0.2,
        angular_speed=0.5,
        stable=False,
        failed=False,
        success=False,
        collision_excess_force=2.0,
        tilt_rad=0.04,
        tilt_speed_sq=0.05,
        grasp_valid=True,
    )
    common = dict(
        dt=0.02,
        weights=cfg["reward"],
        adaptive=cfg["adaptive_reward"],
        shaping=cfg["reward_shaping"],
    )
    reference, _ = reorient_reward(**values, **common)
    result, _ = reorient_reward_values(
        **{k: torch.tensor(v) for k, v in values.items()}, **common, clip=torch.clamp
    )
    assert float(result) == pytest.approx(reference, abs=1e-6)


def test_reward_transfer_allows_only_rewards(tmp_path):
    pytest.importorskip("stable_baselines3")
    import json

    from griprecover.policies.ppo import load_bundle

    # A minimal manifest suffices to check rejection before model loading.
    interface = dict(
        task_config=dict(reorient=dict(target={"angle": 90}, reward={"a": 1})),
        action="20",
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(schema_version=1, interface=interface))
    )
    changed = deepcopy(interface)
    changed["task_config"]["reorient"]["reward_shaping"] = {"version": 1}
    with pytest.raises(ValueError, match="interface"):
        load_bundle(tmp_path, None, changed, training=True)
    with pytest.raises(ValueError, match="explicit training"):
        load_bundle(tmp_path, None, changed, training=False, allow_reward_transfer=True)
    changed["task_config"]["reorient"]["target"]["angle"] = 80
    with pytest.raises(ValueError, match="interface"):
        load_bundle(tmp_path, None, changed, training=True, allow_reward_transfer=True)
