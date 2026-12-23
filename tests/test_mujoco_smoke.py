"""Verify native CPU simulation without opening a viewer."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

SCENE = Path(__file__).resolve().parents[1] / "assets" / "scenes" / "smoke.xml"


def test_gravity_and_ground_contact() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    initial_height = float(data.qpos[2])

    for _ in range(1000):
        mujoco.mj_step(model, data)

    assert data.time == pytest.approx(1000 * model.opt.timestep)
    assert np.isfinite(data.qpos).all()
    assert np.isfinite(data.qvel).all()
    assert 0.02 < data.qpos[2] < 0.04
    assert data.qpos[2] < initial_height
    assert abs(data.qvel[2]) < 0.01
    assert data.ncon >= 1
