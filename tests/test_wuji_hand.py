"""Exercise the actual pinned model, including every actuator channel."""

import numpy as np
import pytest

from griprecover.robots.wuji import WujiHand


@pytest.fixture
def hand() -> WujiHand:
    return WujiHand()


def test_reference_model_contract(hand: WujiHand) -> None:
    assert len(hand.joint_names) == 20
    assert hand.model.nu == 20
    assert hand.model.neq == 0
    assert hand.model.ntendon == 0
    assert hand.model.body("right_palm_link").jntnum[0] == 0
    assert hand.data.ncon == 0  # No initial self/floor penetration at the home pose.
    assert hand.control_timestep == pytest.approx(0.02)
    assert np.all(hand.model.actuator_forcelimited[hand.actuator_ids])
    np.testing.assert_array_equal(
        hand.model.actuator_trnid[hand.actuator_ids, 0], hand.joint_ids
    )


@pytest.mark.parametrize("channel", range(20))
def test_individual_joint_tracking(hand: WujiHand, channel: int) -> None:
    # Zero gravity and a collision-free pose isolate the transmission mapping.
    hand.model.opt.gravity[:] = 0
    hand.reset()
    targets = hand.home.copy()
    targets[channel] += 0.1
    action = hand.targets_to_action(targets)
    for _ in range(50):
        hand.step(action)
    delta = hand.data.qpos[hand.qpos_indices] - hand.home
    assert delta[channel] == pytest.approx(0.1, abs=0.005)
    assert np.max(np.abs(np.delete(delta, channel))) < 0.005
    assert not hand.data.warning.number.any()


def test_action_limits_and_roundtrip(hand: WujiHand) -> None:
    np.testing.assert_allclose(hand.action_to_targets(np.full(20, -2)), hand.lower)
    np.testing.assert_allclose(hand.action_to_targets(np.full(20, 2)), hand.upper)
    np.testing.assert_allclose(
        hand.action_to_targets(hand.targets_to_action(hand.home)), hand.home, atol=1e-15
    )


@pytest.mark.parametrize("action", [np.zeros(19), np.zeros(21), np.full(20, np.nan)])
def test_invalid_actions_rejected(hand: WujiHand, action: np.ndarray) -> None:
    with pytest.raises(ValueError):
        hand.step(action)


def test_gravity_simulation_and_reset(hand: WujiHand) -> None:
    initial_qpos = hand.data.qpos.copy()
    palm = hand.data.body("right_palm_link").xpos.copy()
    for _ in range(100):
        hand.step(hand.demo_action(hand.data.time))
    assert hand.data.time == pytest.approx(2.0)
    assert np.isfinite(hand.data.qpos).all()
    assert not hand.data.warning.number.any()
    np.testing.assert_array_equal(hand.data.body("right_palm_link").xpos, palm)
    hand.reset()
    np.testing.assert_array_equal(hand.data.qpos, initial_qpos)
    np.testing.assert_array_equal(hand.data.qvel, np.zeros(hand.model.nv))
    assert hand.data.time == 0


def test_manual_step_preserves_slider_control(hand: WujiHand) -> None:
    hand.model.opt.gravity[:] = 0
    hand.reset()
    slider_targets = hand.home.copy()
    slider_targets[4] += 0.1
    hand.data.ctrl[hand.actuator_ids] = slider_targets
    for _ in range(50):
        hand.step()
    np.testing.assert_array_equal(hand.data.ctrl[hand.actuator_ids], slider_targets)
    np.testing.assert_allclose(
        hand.data.qpos[hand.qpos_indices], slider_targets, atol=0.005
    )
