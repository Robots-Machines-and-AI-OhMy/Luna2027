import torch

from Simulation.runRover import ACTION_SECONDS
from .episodes import EPISODE_SECONDS, EpisodeMetrics, goal_candidates, reset_rovers, sample_goals
from .policy import CAMERA_IMAGE_SIZE, FEATURE_SIZE, LEGACY_IMAGE_SIZE, Policy, RecurrentPolicy, observe, train_ppo


PROGRESS_WEIGHT = 2.0
SUCCESS_REWARD = 10.0
HAZARD_PENALTY = 10.0


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "rgb_depth_mlp":
        raise ValueError(
            f"{path} uses an older checkpoint format. "
            "Train the RGB/depth MLP with trainRover.py --save rover.pt."
        )
    return checkpoint


class RoverController:
    def __init__(self, scene, obstacles, hazards, training=True, save_path=None, checkpoint=None, gru=True):
        self.training = training
        self.save_path = save_path
        position = scene["robot"].data.root_pos_w.torch[:, :2]
        self.goals = torch.empty_like(position)
        self.image_size = CAMERA_IMAGE_SIZE if checkpoint is None else checkpoint.get("image_size", LEGACY_IMAGE_SIZE)
        self.camera_encoder = checkpoint is None or checkpoint.get("camera_encoder", False)
        self.recurrent = gru if checkpoint is None else checkpoint.get("gru", False)
        self.separate_critic = self.recurrent and (checkpoint is None or checkpoint.get("separate_critic", False))
        policy = RecurrentPolicy if self.recurrent else Policy
        self.model = policy(
            self.image_size, camera_encoder=self.camera_encoder, separate_critic=self.separate_critic,
        ).to(position.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.0003)
        self.rollout = []
        self.updates = 0
        self.metrics = EpisodeMetrics(position)
        self.active = position.new_zeros(len(position), dtype=torch.bool)
        self.action_hazards = position.new_zeros((len(position), 3), dtype=torch.bool)
        self.goal_actions = position.new_zeros(len(position), dtype=torch.long)
        self.leg_start_distance = position.new_zeros(len(position))
        if checkpoint is not None:
            self.load(checkpoint)
        self.attach(scene, obstacles, hazards)

    def attach(self, scene, obstacles, hazards):
        self.scene = scene
        self.hazards = hazards
        self.robot = scene["robot"]
        self.goal_candidates = goal_candidates(self.goals, obstacles)
        ids = torch.arange(len(self.goals), device=self.goals.device)
        position = self.robot.data.root_pos_w.torch[:, :2]
        if self.training:
            position = reset_rovers(self.scene, ids)
        self.assign_goals(ids, position)
        # Training spawns wait one decision for the camera to see the new pose.
        self.active.fill_(not self.training)
        self.action_hazards.zero_()
        self.hidden = position.new_zeros((len(position), FEATURE_SIZE)) if self.recurrent else None
        self.previous_pose = None
        self.metrics.start_arena()

    def assign_goals(self, ids, positions):
        goals = sample_goals(self.goal_candidates, positions)
        self.goals[ids] = goals
        self.leg_start_distance[ids] = torch.linalg.vector_norm(goals - positions, dim=1)
        self.goal_actions[ids] = 0

    def check_hazards(self):
        if self.hazards is not None:
            self.action_hazards |= self.hazards.sample()

    @torch.no_grad()
    def finish_action(self):
        position = self.robot.data.root_pos_w.torch[:, :2]
        distance = torch.linalg.vector_norm(self.goals - position, dim=1)
        reached = (distance <= 0.2) & self.active
        if not self.training:
            ids = reached.nonzero().flatten()
            if len(ids):
                self.assign_goals(ids, position[ids])
            return bool(len(ids))

        self.goal_actions += self.active
        elapsed = self.goal_actions * ACTION_SECONDS
        boulder, crater, wall = (self.action_hazards & self.active[:, None]).unbind(dim=1)
        hazard = boulder | crater | wall
        success = reached & ~hazard
        timeout = (elapsed >= EPISODE_SECONDS) & self.active & ~success
        done = hazard | timeout
        observation, action, log_prob, value, old_distance = self.pending
        leg_progress = (self.leg_start_distance - distance).clamp_min(0)
        reward = (
            PROGRESS_WEIGHT * (old_distance - distance)
            + SUCCESS_REWARD * success
            - 0.1 * elapsed / (elapsed + 10.0)
            - (HAZARD_PENALTY + PROGRESS_WEIGHT * leg_progress) * hazard
        )
        # Timeouts truncate a leg. Hazards end it without a value bootstrap.
        reward = reward + 0.99 * (timeout & ~hazard) * value
        self.rollout.append((observation, action, log_prob, value, reward, done, self.active))
        self.metrics.record(done | success, success)
        self.action_hazards.zero_()

        ids = success.nonzero().flatten()
        if len(ids):
            self.assign_goals(ids, position[ids])
        ids = done.nonzero().flatten()
        if len(ids):
            self.assign_goals(ids, reset_rovers(self.scene, ids))
        self.active = ~done
        if self.recurrent:
            self.hidden = self.hidden * self.active[:, None]
        return False

    def optimize_rollout(self, next_value):
        with torch.enable_grad():
            train_ppo(self.model, self.optimizer, self.rollout, next_value)
        self.rollout.clear()
        self.updates += 1
        self.metrics.report(self.updates)
        if self.save_path and self.updates % 10 == 0:
            self.save(self.save_path)

    @torch.no_grad()
    def finish_rollout(self, camera):
        if self.rollout:
            # Bootstrap unfinished attempts from the last observation on this terrain.
            observation, _ = self.observation(camera)
            _, next_value, _ = self.predict(observation)
            self.optimize_rollout(next_value)

    def observation(self, camera):
        observation = observe(self.robot, camera, self.goals, self.image_size, camera_encoder=self.camera_encoder)
        if not self.recurrent:
            return observation, None

        yaw = self.robot.data.heading_w.torch
        pose = torch.cat((self.robot.data.root_pos_w.torch[:, :2], yaw[:, None]), dim=1)
        previous = pose if self.previous_pose is None else self.previous_pose
        dx, dy, dyaw = (pose - previous).unbind(dim=1)
        cos_yaw, sin_yaw = yaw.cos(), yaw.sin()
        motion = torch.stack((
            dx * cos_yaw + dy * sin_yaw,
            -dx * sin_yaw + dy * cos_yaw,
            torch.atan2(dyaw.sin(), dyaw.cos()),
        ), dim=1)
        return torch.cat((observation, motion.to(observation.dtype) * self.active[:, None]), dim=1), pose

    def predict(self, observation):
        if self.recurrent:
            return self.model(observation, self.hidden, self.active)
        return (*self.model(observation), None)

    @torch.no_grad()
    def choose_action(self, camera):
        observation, pose = self.observation(camera)
        distribution, value, hidden = self.predict(observation)
        if len(self.rollout) == 128:
            self.optimize_rollout(value)
            distribution, value, hidden = self.predict(observation)

        if self.training:
            action = distribution.sample()
            distance = torch.linalg.vector_norm(self.goals - self.robot.data.root_pos_w.torch[:, :2], dim=1)
            inputs = (observation, self.hidden) if self.recurrent else observation
            self.pending = (inputs, action, distribution.log_prob(action).sum(dim=1), value, distance)
        else:
            action = distribution.mean
        self.hidden = hidden
        self.previous_pose = pose
        return (action.tanh() * self.active[:, None]).unbind(dim=1)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save({
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
            "format": "rgb_depth_mlp",
            "image_size": self.image_size,
            "camera_encoder": self.camera_encoder,
            "gru": self.recurrent,
            "separate_critic": self.separate_critic,
        }, temporary)
        temporary.replace(path)
        print(f"Saved {path}", flush=True)

    def load(self, checkpoint):
        self.model.load_state_dict(checkpoint["model"])
        if self.training:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.updates = checkpoint["updates"]
