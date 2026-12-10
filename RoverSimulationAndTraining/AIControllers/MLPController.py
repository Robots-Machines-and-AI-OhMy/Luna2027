import torch

from Simulation.runRover import ACTION_SECONDS
from .checkpoints import FORMAT, checkpoint_model
from .episodes import EPISODE_SECONDS, EpisodeMetrics, goal_candidates, reset_rovers, sample_goals
from .map_policy import MapObservations, MapPolicy
from .policy import CAMERA_IMAGE_SIZE, FEATURE_SIZE, LEGACY_IMAGE_SIZE, RecurrentPolicy, observe, train_ppo


PROGRESS_WEIGHT = 2.0
SUCCESS_REWARD = 10.0
HAZARD_PENALTY = 50.0
ROLLOUT_ACTIONS = 128


class RoverController:
    def __init__(self, scene, backend, *, training, checkpoint=None):
        self.backend = backend
        self.training = training
        self.recurrent = backend == "gru"
        position = scene["robot"].data.root_pos_w.torch[:, :2]
        self.goals = torch.empty_like(position)
        self.image_size = CAMERA_IMAGE_SIZE
        self.camera_encoder = True
        self.separate_critic = True
        if self.recurrent and checkpoint is not None:
            self.image_size = tuple(checkpoint.get("image_size", LEGACY_IMAGE_SIZE))
            self.camera_encoder = checkpoint.get("camera_encoder", False)
            self.separate_critic = checkpoint.get("separate_critic", False)
        if self.recurrent:
            self.model = RecurrentPolicy(
                self.image_size, camera_encoder=self.camera_encoder, separate_critic=self.separate_critic,
            ).to(position.device)
            parameters = self.model.parameters()
        else:
            self.model = MapPolicy().to(position.device)
            parameters = self.model.actor_parameters() + self.model.critic_parameters()
        self.model.train(training)
        self.optimizer = torch.optim.Adam(parameters, lr=0.0003) if training else None
        self.rollout = []
        self.updates = 0
        self.metrics = EpisodeMetrics(position)
        self.active = position.new_zeros(len(position), dtype=torch.bool)
        self.action_hazards = position.new_zeros((len(position), 3), dtype=torch.bool)
        self.goal_actions = position.new_zeros(len(position), dtype=torch.long)
        self.leg_start_distance = position.new_zeros(len(position))
        if checkpoint is not None:
            self.load(checkpoint)

    def attach(self, scene, obstacles, hazards, seed=None):
        self.scene = scene
        self.hazards = hazards
        self.robot = scene["robot"]
        self.goal_candidates = goal_candidates(self.goals, obstacles)
        ids = torch.arange(len(self.goals), device=self.goals.device)
        position = self.robot.data.root_pos_w.torch[:, :2]
        self.generator = None
        self.map_generator = None
        if seed is not None:
            self.generator = torch.Generator(device=position.device).manual_seed(seed)
            self.map_generator = torch.Generator(device=position.device).manual_seed(seed + 1)
        self.map_observations = None if self.recurrent else MapObservations(scene.env_origins)
        if hazards is not None:
            position = self.respawn(ids)
        elif self.map_observations is not None:
            self.map_observations.reset(ids, self.map_generator)
        self.assign_goals(ids, position)
        # Randomized spawns wait one decision for the camera to see the new pose.
        self.active.fill_(hazards is None)
        self.action_hazards.zero_()
        self.hidden = position.new_zeros((len(position), FEATURE_SIZE)) if self.recurrent else None
        self.previous_pose = None
        self.metrics.counts.zero_()

    def respawn(self, ids):
        if self.map_observations is not None:
            self.map_observations.reset(ids, self.map_generator)
        return reset_rovers(self.scene, ids, self.generator)

    def assign_goals(self, ids, positions):
        goals = sample_goals(self.goal_candidates, positions, self.generator)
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
        if self.hazards is None:
            ids = reached.nonzero().flatten()
            if len(ids):
                self.assign_goals(ids, position[ids])
            return bool(len(ids))

        self.goal_actions += self.active
        elapsed = self.goal_actions * ACTION_SECONDS
        boulder, hole, wall = (self.action_hazards & self.active[:, None]).unbind(dim=1)
        hazard = boulder | hole | wall
        success = reached & ~hazard
        timeout = (elapsed >= EPISODE_SECONDS) & self.active & ~success & ~hazard
        done = hazard | timeout
        if self.training:
            observation, action, log_prob, value, old_distance = self.pending
            leg_progress = (self.leg_start_distance - distance).clamp_min(0)
            reward = (
                PROGRESS_WEIGHT * (old_distance - distance)
                + SUCCESS_REWARD * success
                - 0.1 * elapsed / (elapsed + 10.0)
                - (HAZARD_PENALTY + PROGRESS_WEIGHT * leg_progress) * hazard
                + 0.99 * timeout * value
            )
            self.rollout.append((observation, action, log_prob, value, reward, done, self.active))
        self.metrics.record(done | success, success, boulder, hole, wall, timeout)
        self.action_hazards.zero_()

        ids = success.nonzero().flatten()
        if len(ids):
            self.assign_goals(ids, position[ids])
        ids = done.nonzero().flatten()
        if len(ids):
            self.assign_goals(ids, self.respawn(ids))
        self.active = ~done
        if self.recurrent:
            self.hidden = self.hidden * self.active[:, None]
        return False

    @torch.no_grad()
    def finish_rollout(self, camera):
        if not self.rollout:
            return None
        observation, _ = self.observation(camera)
        _, next_value, _ = self.predict(observation)
        rollout, self.rollout = self.rollout, []
        with torch.enable_grad():
            updated = train_ppo(self.model, self.optimizer, rollout, next_value)
        if updated:
            self.updates += 1
            summary = self.metrics.read()
            self.metrics.counts.zero_()
            return summary
        return None

    def observation(self, camera):
        if not self.recurrent:
            return self.map_observations.observe(self.robot, camera, self.goals, self.active), None

        observation = observe(self.robot, camera, self.goals, self.image_size, camera_encoder=self.camera_encoder)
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
        if self.training:
            action = distribution.sample()
            distance = torch.linalg.vector_norm(self.goals - self.robot.data.root_pos_w.torch[:, :2], dim=1)
            inputs = (observation, self.hidden) if self.recurrent else observation
            self.pending = (inputs, action, distribution.log_prob(action).sum(dim=1), value, distance)
        else:
            action = distribution.mean
        self.hidden = hidden
        self.previous_pose = pose
        command = action.tanh() * self.active[:, None]
        if not self.recurrent:
            # Preserve the local-map controller's ratio between the two wheel speeds.
            command = command / command.abs().sum(dim=1, keepdim=True).clamp_min(1)
        return command.unbind(dim=1)

    def checkpoint(self, physics_steps, arena):
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
            "format": FORMAT,
            "backend": self.backend,
            "physics_steps": physics_steps,
            "arena": arena,
            "image_size": self.image_size,
            "camera_encoder": self.camera_encoder,
            "separate_critic": self.separate_critic,
        }

    def load(self, checkpoint):
        if checkpoint_model(checkpoint) != self.backend:
            raise ValueError(f"Checkpoint does not match --model {self.backend}.")
        if checkpoint.get("format") != FORMAT and self.backend == "mlp":
            self.model.load_legacy(checkpoint)
        else:
            self.model.load_state_dict(checkpoint["model"])
        if self.training:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.updates = checkpoint["updates"]
