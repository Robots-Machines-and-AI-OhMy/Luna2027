import numpy as np
import torch
import warp as wp


class RoverHazards:
    def __init__(self, sim, craters):
        self.solver = sim.physics_manager.backend.solver
        labels = self.solver.model.shape_label
        mapping = self.solver.mjc_geom_to_newton_shape.numpy()
        kinds = np.zeros_like(mapping)
        wheels = set()
        for world, geom in zip(*np.nonzero(mapping >= 0)):
            label = labels[mapping[world, geom]]
            if "/Robot/" in label:
                kinds[world, geom] = 1
                if "/wheel_" in label:
                    wheels.add(int(geom))
            elif label.startswith(("/World/rock_", "/World/platform_wall_")):
                kinds[world, geom] = 2
        if len(wheels) != 4:
            raise RuntimeError(f"Expected four rover wheels, found {len(wheels)}")

        self.cpu = self.solver.use_mujoco_cpu
        device = "cpu" if self.cpu else self.solver.mjw_data.contact.geom.device.alias
        self.kinds = torch.as_tensor(kinds, device=device)
        self.wheels = torch.tensor(sorted(wheels), device=device)
        self.craters = torch.tensor(craters, dtype=torch.float32, device=device).reshape(-1, 4)
        if not self.cpu:
            self.contact_slots = torch.arange(self.solver.mjw_data.naconmax, device=device)

    def in_crater(self, geom_positions):
        wheels = geom_positions[:, self.wheels, :2]
        offsets = wheels[:, :, None] - self.craters[:, :2]
        # Flag a wheel when its center is 80% of the crater radius from the center.
        inside = offsets.square().sum(dim=-1) < (self.craters[:, 2] * 0.4).square()
        return inside.flatten(1).any(dim=1)

    def sample(self):
        if self.cpu:
            data = self.solver.mj_data
            kinds = self.kinds[0, data.contact.geom]
            hit = (kinds == 1).any(dim=1) & (kinds == 2).any(dim=1)
            contact = (hit & (torch.as_tensor(data.contact.dist) <= 0)).any()
            positions = torch.as_tensor(data.geom_xpos, dtype=torch.float32)[None]
            return contact | self.in_crater(positions)

        data = self.solver.mjw_data
        contact = data.contact
        worlds = wp.to_torch(contact.worldid).long().clamp(0, data.nworld - 1)
        geoms = wp.to_torch(contact.geom).long()
        valid = ((geoms >= 0) & (geoms < self.kinds.shape[1])).all(dim=1)
        kinds = self.kinds[worlds[:, None], geoms.clamp(0, self.kinds.shape[1] - 1)]
        hit = (kinds == 1).any(dim=1) & (kinds == 2).any(dim=1)
        hit &= valid & (self.contact_slots < wp.to_torch(data.nacon)) & (wp.to_torch(contact.dist) <= 0)
        counts = torch.zeros(data.nworld, dtype=torch.int32, device=hit.device)
        counts.index_add_(0, worlds, hit.int())
        return (counts > 0) | self.in_crater(wp.to_torch(data.geom_xpos))
