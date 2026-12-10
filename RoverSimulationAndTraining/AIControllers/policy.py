import torch
from torch import nn

IMAGE_SIZE = (24, 40)
CAMERA_IMAGE_SIZE = (94, 168)
DEPTH_MIN = 0.3
DEPTH_MAX = 40.0
DEPTH_DETAIL_DISTANCE = 20.0
FEATURE_SIZE = 64
SEQUENCE_LENGTH = 32
MINIBATCH_SIZE = 256
PPO_EPOCHS = 4
PPO_KL_LIMIT = 1.5 * 0.015


def observe(robot, camera, goals, image_size=IMAGE_SIZE, *, camera_encoder=False):
    rgb = camera.data.output["rgb"].torch.permute(0, 3, 1, 2).float() / 255.0
    depth = camera.data.output["distance_to_image_plane"].torch.permute(0, 3, 1, 2)
    valid = torch.isfinite(depth) & (depth >= DEPTH_MIN) & (depth <= DEPTH_MAX)
    if camera_encoder:
        # Keep a useful linear depth signal across the arena and reserve zero for invalid reads.
        fraction = (depth.clamp(DEPTH_MIN, DEPTH_DETAIL_DISTANCE) - DEPTH_MIN) / (
            DEPTH_DETAIL_DISTANCE - DEPTH_MIN
        )
        near = (255 - 254 * fraction) / 255
    else:
        near = DEPTH_MIN / depth.clamp(min=DEPTH_MIN)
    near = torch.where(valid, near, 0.0)
    rgb = nn.functional.adaptive_avg_pool2d(rgb, image_size)
    near = nn.functional.adaptive_max_pool2d(near, image_size)

    x, y = (goals - robot.data.root_pos_w.torch[:, :2]).unbind(dim=1)
    yaw = robot.data.heading_w.torch
    forward = x * yaw.cos() + y * yaw.sin()
    left = -x * yaw.sin() + y * yaw.cos()
    distance = torch.hypot(x, y)
    direction = distance.clamp_min(0.001)
    goal = torch.stack((forward / direction, left / direction, distance / 10), dim=1)
    observation = torch.cat((rgb.flatten(1), near.flatten(1), goal), dim=1)
    # The camera occupies most of the rollout buffer. Decode to float32 per minibatch.
    return observation.half() if camera_encoder else observation


def make_camera_encoder():
    return nn.Sequential(
        nn.Conv2d(4, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
        nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        nn.AdaptiveMaxPool2d((4, 7)),
        nn.Flatten(),
    )


def make_feature_layers(input_size, width, feature_size):
    return nn.Sequential(
        nn.Linear(input_size, width),
        nn.ReLU(),
        nn.Linear(width, feature_size),
        nn.ReLU(),
    )


class Policy(nn.Module):
    def __init__(self, image_size=IMAGE_SIZE, motion_features=0, *,
                 camera_encoder=False, separate_critic=False, feature_width=128, feature_size=FEATURE_SIZE):
        super().__init__()
        height, width = image_size
        self.image_size = image_size
        self.image_elements = 4 * height * width
        self.camera_encoder = make_camera_encoder() if camera_encoder else None
        visual_features = 32 * 4 * 7 if camera_encoder else self.image_elements
        input_size = visual_features + 3 + motion_features
        self.layers = make_feature_layers(input_size, feature_width, feature_size)
        self.actor = nn.Linear(feature_size, 2)
        self.critic = nn.Linear(feature_size, 1)
        self.value_camera_encoder = make_camera_encoder() if separate_critic and camera_encoder else None
        self.value_layers = make_feature_layers(input_size, feature_width, feature_size) if separate_critic else None
        self.log_std = nn.Parameter(torch.full((2,), -0.7))
        if camera_encoder:
            with torch.no_grad():
                self.actor.weight.mul_(0.01)
                self.actor.bias.zero_()

    def forward(self, observation):
        return self.action_and_value(self.features(observation), observation)

    def features(self, observation):
        return self.encode(observation, self.camera_encoder, self.layers)

    def encode(self, observation, camera_encoder, layers):
        if camera_encoder is not None:
            image = observation[..., :self.image_elements].reshape(-1, 4, *self.image_size).float()
            visual = camera_encoder(image).reshape(*observation.shape[:-1], -1)
            navigation = observation[..., self.image_elements:].float()
            observation = torch.cat((visual, navigation), dim=-1)
        return layers(observation)

    def action_and_value(self, features, observation):
        distribution = torch.distributions.Normal(
            self.actor(features), self.log_std.exp(),
        )
        if self.value_layers is not None:
            features = self.encode(observation, self.value_camera_encoder, self.value_layers)
        return distribution, self.critic(features).squeeze(-1)

    def clip_gradients(self, max_norm):
        if self.value_layers is None:
            nn.utils.clip_grad_norm_(self.parameters(), max_norm)
            return
        value_parameters = [*self.critic.parameters(), *self.value_layers.parameters()]
        if self.value_camera_encoder is not None:
            value_parameters.extend(self.value_camera_encoder.parameters())
        value_parameter_set = set(value_parameters)
        actor_parameters = (parameter for parameter in self.parameters() if parameter not in value_parameter_set)
        nn.utils.clip_grad_norm_(actor_parameters, max_norm)
        nn.utils.clip_grad_norm_(value_parameters, max_norm)


class RecurrentPolicy(Policy):
    def __init__(self):
        state_size = 256
        super().__init__(
            CAMERA_IMAGE_SIZE, motion_features=3, camera_encoder=True, separate_critic=True,
            feature_width=680, feature_size=state_size,
        )
        # Keep input scale from growing into the GRU's saturated gate regions.
        self.input_norm = nn.LayerNorm(state_size, elementwise_affine=False)
        self.gru = nn.GRUCell(state_size, state_size)

    def features(self, observation):
        return self.input_norm(super().features(observation))

    def forward(self, observation, hidden, active):
        hidden = self.gru(self.features(observation), hidden) * active[:, None]
        return (*self.action_and_value(hidden, observation), hidden)

    def sequence(self, observations, hidden, active):
        states = []
        for features, mask in zip(self.features(observations), active):
            hidden = self.gru(features, hidden) * mask[:, None]
            states.append(hidden)
        return torch.stack(states)


def feed_forward_batches(model, observations, active, targets):
    structured = isinstance(observations[0], tuple)
    if structured:
        observations = tuple(torch.stack(field).flatten(0, 1) for field in zip(*observations))
    else:
        observations = torch.stack(observations).flatten(0, 1)
    targets = [target.flatten(0, 1) for target in targets]
    valid = active.flatten().nonzero().flatten()
    for _ in range(PPO_EPOCHS):
        order = torch.randperm(len(valid), device=valid.device)
        for indices in order.split(MINIBATCH_SIZE):
            batch = valid[indices]
            inputs = tuple(field[batch] for field in observations) if structured else observations[batch]
            yield model(inputs), [target[batch] for target in targets]


def recurrent_batches(model, inputs, active, targets):
    observations, hidden = map(torch.stack, zip(*inputs))
    steps, worlds = active.shape
    offsets = torch.arange(min(steps, SEQUENCE_LENGTH), device=active.device)
    starts = torch.arange(0, steps, SEQUENCE_LENGTH, device=active.device)
    # Shuffle whole chunks. Each chunk follows one rover in chronological order.
    for _ in range(PPO_EPOCHS):
        order = torch.randperm(len(starts) * worlds, device=active.device)
        for batch in order.split(MINIBATCH_SIZE // SEQUENCE_LENGTH):
            start, world = starts[batch // worlds], batch % worlds
            step = start[None, :] + offsets[:, None]
            in_rollout = step < steps
            step = step.clamp_max(steps - 1)
            valid = in_rollout & active[step, world]
            if valid.any():
                frames = observations[step, world]
                features = model.sequence(frames, hidden[start, world], valid)
                critic_input = frames[valid] if model.value_layers is not None else None
                yield model.action_and_value(features[valid], critic_input), [
                    target[step, world][valid] for target in targets
                ]


def train_ppo(model, optimizer, rollout, next_value):
    observations, *fields = zip(*rollout)
    actions, old_log_probs, values, rewards, done, active = map(torch.stack, fields)
    advantages = torch.zeros_like(rewards)
    advantage = torch.zeros_like(next_value)
    for step in reversed(range(len(rollout))):
        continues = ~done[step]
        delta = rewards[step] + 0.99 * next_value * continues - values[step]
        advantage = (delta + 0.99 * 0.95 * continues * advantage) * active[step]
        advantages[step] = advantage
        next_value = values[step]

    returns = advantages + values
    valid_advantages = advantages[active]
    if not len(valid_advantages):
        return False
    if len(valid_advantages) > 1:
        advantages[active] = (
            (valid_advantages - valid_advantages.mean()) / (valid_advantages.std(unbiased=False) + 1e-8)
        )

    batches = recurrent_batches if isinstance(model, RecurrentPolicy) else feed_forward_batches
    targets = actions, old_log_probs, advantages, returns
    updated = False
    for (distribution, value), (action, old_log_prob, advantage, target_return) in batches(
        model, observations, active, targets,
    ):
        log_probs = distribution.log_prob(action).sum(dim=-1)
        log_ratio = log_probs - old_log_prob
        ratio = log_ratio.exp()
        with torch.no_grad():
            kl = ((ratio - 1) - log_ratio).mean()
        if kl > PPO_KL_LIMIT:
            break
        gain = ratio * advantage
        clipped_gain = ratio.clamp(0.8, 1.2) * advantage
        policy_loss = -torch.minimum(gain, clipped_gain).mean()
        value_loss = (value - target_return).square().mean()
        entropy = distribution.entropy().sum(dim=-1).mean()
        loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
        optimizer.zero_grad()
        loss.backward()
        model.clip_gradients(0.5)
        optimizer.step()
        updated = True
        with torch.no_grad():
            model.log_std.clamp_(-3, 0)
    return updated
