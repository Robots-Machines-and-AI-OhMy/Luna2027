"""The local-map MLP and its camera, map, and navigation observations."""

import torch
from torch import nn

from .localmap import MAP_CHANNELS, MAP_WINDOW, LocalMaps
from .policy import CAMERA_IMAGE_SIZE


CAMERA_GRID = (4, 7)
CAMERA_FEATURES = 16 * 4 * 7
MAP_FEATURES = 8 * (MAP_WINDOW // 4) ** 2


def camera_encoder():
    return nn.Sequential(
        nn.Conv2d(4, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(32, 16, kernel_size=3, padding=1), nn.ReLU(),
        nn.AdaptiveMaxPool2d(CAMERA_GRID), nn.Flatten(),
    )


def map_encoder():
    return nn.Sequential(
        nn.Conv2d(MAP_CHANNELS, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 8, kernel_size=1), nn.ReLU(),
        nn.Flatten(),
    )


class MapPolicy(nn.Module):
    # These names map the multipart checkpoints on main to this module.
    LEGACY_MODULES = {
        "camera": "camera_encoder",
        "map": "map_encoder",
        "model": "actor",
        "value_camera": "value_camera_encoder",
        "value_map": "value_map_encoder",
        "value": "critic",
    }

    def __init__(self):
        super().__init__()
        features = CAMERA_FEATURES + MAP_FEATURES + 6
        self.camera_encoder = camera_encoder()
        self.map_encoder = map_encoder()
        self.actor = nn.Sequential(
            nn.Linear(features, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 2),
        )
        self.value_camera_encoder = camera_encoder()
        self.value_map_encoder = map_encoder()
        self.critic = nn.Sequential(
            nn.Linear(features, 256), nn.Tanh(), nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((2,), -0.693147))
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()

    def forward(self, observation):
        rgb, depth, local_map, navigation = observation
        image = torch.cat((rgb.float() / 255, depth.float()), dim=1)
        local_map = local_map.float() / 255
        actor = torch.cat((self.camera_encoder(image), self.map_encoder(local_map), navigation), dim=1)
        critic = torch.cat((self.value_camera_encoder(image), self.value_map_encoder(local_map), navigation), dim=1)
        return torch.distributions.Normal(self.actor(actor), self.log_std.exp()), self.critic(critic).squeeze(1)

    def actor_parameters(self):
        return [*self.camera_encoder.parameters(), *self.map_encoder.parameters(), *self.actor.parameters(), self.log_std]

    def critic_parameters(self):
        return [*self.critic.parameters(), *self.value_camera_encoder.parameters(), *self.value_map_encoder.parameters()]

    def clip_gradients(self, max_norm):
        nn.utils.clip_grad_norm_(self.actor_parameters(), max_norm)
        nn.utils.clip_grad_norm_(self.critic_parameters(), max_norm)

    @torch.no_grad()
    def load_legacy(self, checkpoint):
        for key, attribute in self.LEGACY_MODULES.items():
            getattr(self, attribute).load_state_dict(checkpoint[key])
        self.log_std.copy_(checkpoint["log_std"]).clamp_(-3, 0)


class MapObservations:
    def __init__(self, origins):
        self.origins = origins[:, :2]
        self.maps = LocalMaps(len(origins), origins.device)
        self.frame_angle = origins.new_zeros(len(origins))
        self.frame_offset = origins.new_zeros((len(origins), 2))

    def reset(self, ids, generator=None):
        self.maps.clear(ids)
        self.frame_angle[ids] = self.frame_angle[ids].uniform_(-torch.pi, torch.pi, generator=generator)
        self.frame_offset[ids] = self.frame_offset[ids].uniform_(-5, 5, generator=generator)

    def observe(self, robot, camera, goals, active):
        rgb = camera.data.output["rgb"].torch.permute(0, 3, 1, 2)
        depth = camera.data.output["distance_to_image_plane"].torch.permute(0, 3, 1, 2)
        valid = torch.isfinite(depth) & (depth >= 0.3) & (depth <= 20.0)
        nearness = 1 - (depth.clamp(0.3, 5.0) - 0.3) / (5.0 - 0.3)
        encoded = torch.where(valid, (1 + 254 * nearness) / 255, 0.0)
        rgb = nn.functional.adaptive_avg_pool2d(rgb.float(), CAMERA_IMAGE_SIZE).round().to(torch.uint8)
        encoded = nn.functional.adaptive_max_pool2d(encoded, CAMERA_IMAGE_SIZE).half()

        position = robot.data.root_pos_w.torch[:, :2]
        yaw = robot.data.heading_w.torch
        self.maps.integrate(camera, torch.where(valid, depth, 0.0)[:, 0], self.origins, active)
        local_map = self.maps.window(position, yaw, self.origins)
        dx, dy = (goals - position).unbind(dim=1)
        goal = torch.stack((dx * yaw.cos() + dy * yaw.sin(), -dx * yaw.sin() + dy * yaw.cos()), dim=1)
        x, y = position.unbind(dim=1)
        cos_frame, sin_frame = self.frame_angle.cos(), self.frame_angle.sin()
        map_position = torch.stack((x * cos_frame - y * sin_frame, x * sin_frame + y * cos_frame), dim=1)
        map_position += self.frame_offset
        distance = torch.linalg.vector_norm(goal, dim=1, keepdim=True)
        navigation = torch.cat((
            map_position * 0.1, goal / distance.clamp_min(1e-3), distance * 0.2, distance.clamp(max=1.0),
        ), dim=1)
        return rgb, encoded, local_map, navigation
