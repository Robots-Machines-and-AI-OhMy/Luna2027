import torch
from torch import nn


IMAGE_SIZE = (12, 20)
INPUT_SIZE = 4 * IMAGE_SIZE[0] * IMAGE_SIZE[1] + 3


def observe(robot, camera, goals):
    rgb = camera.data.output["rgb"].torch.permute(0, 3, 1, 2).float() / 255.0
    depth = camera.data.output["distance_to_image_plane"].torch.permute(0, 3, 1, 2)
    valid = torch.isfinite(depth) & (depth >= 0.3) & (depth <= 20)
    near = torch.where(valid, 0.3 / depth.clamp(min=0.3), 0.0)
    rgb = nn.functional.adaptive_avg_pool2d(rgb, IMAGE_SIZE)
    near = nn.functional.adaptive_max_pool2d(near, IMAGE_SIZE)

    x, y = (goals - robot.data.root_pos_w.torch[:, :2]).unbind(dim=1)
    yaw = robot.data.heading_w.torch
    forward = x * yaw.cos() + y * yaw.sin()
    left = -x * yaw.sin() + y * yaw.cos()
    distance = torch.hypot(x, y)
    direction = distance.clamp_min(0.001)
    goal = torch.stack((forward / direction, left / direction, distance / 10), dim=1)
    return torch.cat((rgb.flatten(1), near.flatten(1), goal), dim=1)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(INPUT_SIZE, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.actor = nn.Linear(64, 2)
        self.critic = nn.Linear(64, 1)
        self.log_std = nn.Parameter(torch.full((2,), -0.7))

    def forward(self, observation):
        features = self.layers(observation)
        distribution = torch.distributions.Normal(
            self.actor(features), self.log_std.exp(),
        )
        return distribution, self.critic(features).squeeze(-1)


def train_ppo(model, optimizer, rollout, next_value):
    observations, actions, old_log_probs, values, rewards, done, active = (
        torch.stack(items) for items in zip(*rollout)
    )
    advantages = torch.zeros_like(rewards)
    advantage = torch.zeros_like(next_value)
    for step in reversed(range(len(rollout))):
        continues = ~done[step]
        delta = rewards[step] + 0.99 * next_value * continues - values[step]
        advantage = (delta + 0.99 * 0.95 * continues * advantage) * active[step]
        advantages[step] = advantage
        next_value = values[step]

    returns = (advantages + values)[active]
    if not len(returns):
        return
    observations = observations[active]
    actions = actions[active]
    old_log_probs = old_log_probs[active]
    advantages = advantages[active]
    if len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    for batch in torch.randperm(len(returns), device=returns.device).split(256):
        distribution, value = model(observations[batch])
        log_probs = distribution.log_prob(actions[batch]).sum(dim=-1)
        ratio = (log_probs - old_log_probs[batch]).exp()
        gain = ratio * advantages[batch]
        clipped_gain = ratio.clamp(0.8, 1.2) * advantages[batch]
        policy_loss = -torch.minimum(gain, clipped_gain).mean()
        value_loss = (value - returns[batch]).square().mean()
        entropy = distribution.entropy().sum(dim=-1).mean()
        loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        with torch.no_grad():
            model.log_std.clamp_(-3, 0)
