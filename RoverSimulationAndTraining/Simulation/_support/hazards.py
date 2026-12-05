"""Read rover hazard contacts from the active MuJoCo solver."""

import numpy as np
import torch
import warp as wp


class RoverHazards:
    def __init__(self, sim):
        self.solver = sim.physics_manager.backend.solver
        labels = self.solver.model.shape_label
        mapping = self.solver.mjc_geom_to_newton_shape.numpy()
        self.geom_kind = np.zeros_like(mapping)
        for world, geom in zip(*np.nonzero(mapping >= 0)):
            label = labels[mapping[world, geom]]
            if "/Robot/" in label:
                self.geom_kind[world, geom] = 1
            elif label.startswith("/World/rock_"):
                self.geom_kind[world, geom] = 2
            elif label.startswith("/World/Ground/TerrainPiece_"):
                self.geom_kind[world, geom] = 3
            elif label.startswith("/World/platform_wall_"):
                self.geom_kind[world, geom] = 4

        if not self.solver.use_mujoco_cpu:
            data = self.solver.mjw_data
            self.device_kinds = torch.as_tensor(self.geom_kind, device=data.contact.geom.device.alias)
            self.contact_slots = torch.arange(data.naconmax, device=self.device_kinds.device)

    def sample(self):
        """Return per-rover flags for boulder, crater, and wall contact, in that order."""
        if self.solver.use_mujoco_cpu:
            contacts = self.solver.mj_data.contact
            kinds = self.geom_kind[0, contacts.geom]
            rover = (kinds == 1).any(axis=1)
            touching = rover & (contacts.dist <= 0)
            boulder = touching & (kinds == 2).any(axis=1)
            crater = rover & (kinds == 3).any(axis=1) & (contacts.pos[:, 2] < -0.035)
            wall = touching & (kinds == 4).any(axis=1)
            return torch.tensor([[boulder.any(), crater.any(), wall.any()]], dtype=torch.bool)

        data = self.solver.mjw_data
        contacts = data.contact
        worlds = wp.to_torch(contacts.worldid).long().clamp(0, data.nworld - 1)
        geoms = wp.to_torch(contacts.geom).long()
        kinds = self.device_kinds[worlds[:, None], geoms.clamp(0, self.geom_kind.shape[1] - 1)]
        active = self.contact_slots < wp.to_torch(data.nacon)
        valid_pair = ((geoms >= 0) & (geoms < self.geom_kind.shape[1])).all(dim=1)
        rover = active & valid_pair & (kinds == 1).any(dim=1)
        touching = rover & (wp.to_torch(contacts.dist) <= 0)
        boulder = touching & (kinds == 2).any(dim=1)
        crater = rover & (kinds == 3).any(dim=1) & (wp.to_torch(contacts.pos)[:, 2] < -0.035)
        wall = touching & (kinds == 4).any(dim=1)
        flags = torch.stack((boulder, crater, wall), dim=1).int()
        counts = flags.new_zeros((data.nworld, flags.shape[1]))
        counts.index_add_(0, worlds, flags)
        return counts > 0
