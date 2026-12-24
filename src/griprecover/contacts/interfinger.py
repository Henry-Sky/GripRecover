"""Aggregate normal contact force by the ten unordered pairs of five fingers."""

import mujoco
import numpy as np


def pair_index(low, high):
    return low * (9 - low) // 2 + high - low - 1


def interfinger_forces(model, data, geom_regions, threshold_n):
    forces = np.zeros(10)
    for index, contact in enumerate(data.contact):
        a, b = geom_regions[contact.geom]
        if not (0 <= a < 5 and 0 <= b < 5 and a != b):
            continue
        if contact.efc_address < 0:
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, force)
        if force[0] >= threshold_n:
            forces[pair_index(min(a, b), max(a, b))] += max(0.0, force[0])
    return forces
