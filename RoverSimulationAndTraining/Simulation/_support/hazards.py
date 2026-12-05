"""Read rover hazard events from the active MuJoCo solver."""

import numpy as np
import torch
import warp as wp


# A wheel has entered a crater once its center is this far inside the rim (fraction of the radius).
# The rigid chassis rests on its other three wheels, so a wheel over a crater rarely touches the bowl.
CRATER_ENTRY_FRACTION = 0.8


class RoverHazards:
    def __init__(self, sim, craters=()):
        """`craters` holds (x, y, width, depth) tuples from the scene layout."""
        self.solver = sim.physics_manager.backend.solver
        labels = self.solver.model.shape_label
        mapping = self.solver.mjc_geom_to_newton_shape.numpy()
        self.geom_kind = np.zeros_like(mapping)
        wheel_geoms = set()
        for world, geom in zip(*np.nonzero(mapping >= 0)):
            label = labels[mapping[world, geom]]
            if "/Robot/" in label:
                self.geom_kind[world, geom] = 1
                if "/wheel_" in label:
                    wheel_geoms.add(int(geom))
            elif label.startswith("/World/rock_"):
                self.geom_kind[world, geom] = 2
            elif label.startswith("/World/platform_wall_"):
                self.geom_kind[world, geom] = 4
        if len(wheel_geoms) != 4:
            raise RuntimeError(f"Expected 4 rover wheel geoms, found {len(wheel_geoms)}.")
        self.wheel_geoms = sorted(wheel_geoms)

        device = "cpu"
        if not self.solver.use_mujoco_cpu:
            data = self.solver.mjw_data
            device = data.contact.geom.device.alias
            self.device_kinds = torch.as_tensor(self.geom_kind, device=device)
            self.contact_slots = torch.arange(data.naconmax, device=device)
        craters = torch.tensor(craters, dtype=torch.float32, device=device).reshape(-1, 4)
        self.crater_centers = craters[:, :2]
        self.crater_entry_radius = craters[:, 2] / 2 * CRATER_ENTRY_FRACTION
        self.wheel_index = torch.tensor(self.wheel_geoms, device=device)

    def _in_crater(self, geom_xpos):
        """geom_xpos is (worlds, geoms, 3); returns a per-world flag."""
        wheels = geom_xpos[:, self.wheel_index, :2]
        offsets = wheels[:, :, None, :] - self.crater_centers
        inside = torch.linalg.vector_norm(offsets, dim=-1) < self.crater_entry_radius
        return inside.flatten(1).any(dim=1)

    def sample(self):
        """Return per-rover flags for boulder, crater, and wall events, in that order."""
        if self.solver.use_mujoco_cpu:
            mj_data = self.solver.mj_data
            contacts = mj_data.contact
            kinds = self.geom_kind[0, contacts.geom]
            touching = (kinds == 1).any(axis=1) & (contacts.dist <= 0)
            boulder = touching & (kinds == 2).any(axis=1)
            wall = touching & (kinds == 4).any(axis=1)
            crater = self._in_crater(torch.as_tensor(mj_data.geom_xpos, dtype=torch.float32)[None])
            return torch.tensor([[boulder.any(), bool(crater[0]), wall.any()]], dtype=torch.bool)

        data = self.solver.mjw_data
        contacts = data.contact
        worlds = wp.to_torch(contacts.worldid).long().clamp(0, data.nworld - 1)
        geoms = wp.to_torch(contacts.geom).long()
        kinds = self.device_kinds[worlds[:, None], geoms.clamp(0, self.geom_kind.shape[1] - 1)]
        active = self.contact_slots < wp.to_torch(data.nacon)
        valid_pair = ((geoms >= 0) & (geoms < self.geom_kind.shape[1])).all(dim=1)
        touching = active & valid_pair & (kinds == 1).any(dim=1) & (wp.to_torch(contacts.dist) <= 0)
        boulder = touching & (kinds == 2).any(dim=1)
        wall = touching & (kinds == 4).any(dim=1)
        flags = torch.stack((boulder, wall), dim=1).int()
        counts = flags.new_zeros((data.nworld, flags.shape[1]))
        counts.index_add_(0, worlds, flags)
        boulder, wall = (counts > 0).unbind(dim=1)
        crater = self._in_crater(wp.to_torch(data.geom_xpos))
        return torch.stack((boulder, crater, wall), dim=1)
