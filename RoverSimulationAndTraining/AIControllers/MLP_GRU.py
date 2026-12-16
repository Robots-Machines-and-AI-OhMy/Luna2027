"""Camera input and MLP + GRU policy for the rover."""

import torch
from torch import nn

from Simulation.RoverSimulation import CAMERA_IMAGE_SIZE


DEPTH_MIN = 0.3
DEPTH_MAX = 40.0
DEPTH_DETAIL_DISTANCE = 20.0


def observe(robot, camera, goals, previous_pose, active):
    rgb = camera.data.output["rgb"].torch.permute(0, 3, 1, 2).float() / 255.0
    depth = camera.data.output["distance_to_image_plane"].torch.permute(0, 3, 1, 2)
    valid = torch.isfinite(depth) & (depth >= DEPTH_MIN) & (depth <= DEPTH_MAX)
    fraction = (depth.clamp(DEPTH_MIN, DEPTH_DETAIL_DISTANCE) - DEPTH_MIN) / (
        DEPTH_DETAIL_DISTANCE - DEPTH_MIN
    )
    near = (255 - 254 * fraction) / 255
    near = torch.where(valid, near, 0.0)
    rgb = nn.functional.adaptive_avg_pool2d(rgb, CAMERA_IMAGE_SIZE)
    near = nn.functional.adaptive_max_pool2d(near, CAMERA_IMAGE_SIZE)

    x, y = (goals - robot.data.root_pos_w.torch[:, :2]).unbind(dim=1)
    yaw = robot.data.heading_w.torch
    forward = x * yaw.cos() + y * yaw.sin()
    left = -x * yaw.sin() + y * yaw.cos()
    distance = torch.hypot(x, y)
    direction = distance.clamp_min(0.001)
    goal = torch.stack((forward / direction, left / direction, distance / 10), dim=1)
    observation = torch.cat((rgb.flatten(1), near.flatten(1), goal), dim=1)

    pose = torch.cat((robot.data.root_pos_w.torch[:, :2], yaw[:, None]), dim=1)
    previous = pose if previous_pose is None else previous_pose
    dx, dy, dyaw = (pose - previous).unbind(dim=1)
    cos_yaw, sin_yaw = yaw.cos(), yaw.sin()
    # Express the change in pose in the rover's frame.
    motion = torch.stack((
        dx * cos_yaw + dy * sin_yaw,
        -dx * sin_yaw + dy * cos_yaw,
        torch.atan2(dyaw.sin(), dyaw.cos()),
    ), dim=1)
    return torch.cat((observation.half(), motion.half() * active[:, None]), dim=1), pose


class RecurrentPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        state_size = 256
        self.image_size = CAMERA_IMAGE_SIZE
        height, width = self.image_size
        self.image_elements = 4 * height * width
        input_size = 32 * 4 * 7 + 6

        self.camera_encoder = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool2d((4, 7)),
            nn.Flatten(),
        )
        self.layers = nn.Sequential(
            nn.Linear(input_size, 680),
            nn.ReLU(),
            nn.Linear(680, state_size),
            nn.ReLU(),
        )
        self.actor = nn.Linear(state_size, 2)
        self.critic = nn.Linear(state_size, 1)

        self.value_camera_encoder = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool2d((4, 7)),
            nn.Flatten(),
        )
        self.value_layers = nn.Sequential(
            nn.Linear(input_size, 680),
            nn.ReLU(),
            nn.Linear(680, state_size),
            nn.ReLU(),
        )
        self.log_std = nn.Parameter(torch.full((2,), -0.7))
        with torch.no_grad():
            self.actor.weight.mul_(0.01)
            self.actor.bias.zero_()
        self.input_norm = nn.LayerNorm(state_size, elementwise_affine=False)
        self.gru = nn.GRUCell(state_size, state_size)

    def features(self, observation):
        return self.input_norm(self.encode(observation, self.camera_encoder, self.layers))

    def encode(self, observation, camera_encoder, layers):
        image = observation[..., :self.image_elements].reshape(-1, 4, *self.image_size).float()
        visual = camera_encoder(image).reshape(*observation.shape[:-1], -1)
        navigation = observation[..., self.image_elements:].float()
        return layers(torch.cat((visual, navigation), dim=-1))

    def action_and_value(self, features, observation):
        distribution = torch.distributions.Normal(
            self.actor(features), self.log_std.exp(),
        )
        value_features = self.encode(observation, self.value_camera_encoder, self.value_layers)
        return distribution, self.critic(value_features).squeeze(-1)

    def clip_gradients(self, max_norm):
        value_parameters = [
            *self.critic.parameters(),
            *self.value_layers.parameters(),
            *self.value_camera_encoder.parameters(),
        ]
        value_parameter_set = set(value_parameters)
        actor_parameters = (
            parameter for parameter in self.parameters() if parameter not in value_parameter_set
        )
        nn.utils.clip_grad_norm_(actor_parameters, max_norm)
        nn.utils.clip_grad_norm_(value_parameters, max_norm)

    def forward(self, observation, hidden, active):
        # Clear the hidden state for inactive rovers.
        hidden = self.gru(self.features(observation), hidden) * active[:, None]
        return (*self.action_and_value(hidden, observation), hidden)

    def sequence(self, observations, hidden, active):
        states = []
        for features, mask in zip(self.features(observations), active):
            hidden = self.gru(features, hidden) * mask[:, None]
            states.append(hidden)
        return torch.stack(states)
