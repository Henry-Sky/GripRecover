"""Aggregate object contacts by finger/palm, using force magnitudes in newtons."""

import mujoco
import numpy as np

REGIONS = ("finger1", "finger2", "finger3", "finger4", "finger5", "palm")


class ObjectContacts:
    def __init__(self, model: mujoco.MjModel, threshold_n: float) -> None:
        self.model = model
        self.threshold_n = threshold_n
        self.object_geom = model.geom("object_geom").id
        self.floor_geom = model.geom("floor").id
        self.palm_body = model.body("right_palm_link").id
        self.geom_regions = np.full(model.ngeom, -1, dtype=int)
        for geom in range(model.ngeom):
            body_name = model.body(int(model.geom_bodyid[geom])).name
            if body_name == "right_palm_link":
                self.geom_regions[geom] = 5
            for finger in range(1, 6):
                if body_name.startswith(f"right_finger{finger}_"):
                    self.geom_regions[geom] = finger - 1

    def read(self, data: mujoco.MjData) -> dict:
        counts = np.zeros(6, dtype=np.int32)
        normal = np.zeros(6)
        tangential = np.zeros(6)
        position_sum = np.zeros((6, 3))
        floor_contact = False
        min_distance = 0.0
        palm_rotation = data.xmat[self.palm_body].reshape(3, 3)
        for index, contact in enumerate(data.contact):
            g1, g2 = int(contact.geom[0]), int(contact.geom[1])
            if self.object_geom not in (g1, g2):
                continue
            min_distance = min(min_distance, float(contact.dist))
            if contact.efc_address < 0:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(self.model, data, index, force)
            fn = max(0.0, float(force[0]))
            if fn < self.threshold_n:
                continue
            other = g1 if g2 == self.object_geom else g2
            floor_contact |= other == self.floor_geom
            region = self.geom_regions[other]
            if region < 0:
                continue
            counts[region] += 1
            normal[region] += fn
            tangential[region] += np.linalg.norm(force[1:3])
            local_position = palm_rotation.T @ (contact.pos - data.xpos[self.palm_body])
            position_sum[region] += fn * local_position
        mask = counts > 0
        positions = np.zeros((6, 3))
        positions[mask] = position_sum[mask] / normal[mask, None]
        return {
            "mask": mask.astype(np.float32),
            "count": counts,
            "normal_force_n": normal.astype(np.float32),
            "tangential_force_n": tangential.astype(np.float32),
            "position_palm_m": positions.astype(np.float32),
            "floor_contact": bool(floor_contact),
            "min_object_contact_distance_m": min_distance,
        }
