from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn as nn
from .episodes import EPISODE_SECONDS, EpisodeMetrics, goal_candidates, reset_rovers, sample_goals
from .ppo import ROLLOUT_ACTIONS, optimize

# Reward per 0.1 s decision. Balanced so a hazard-blind rover still does better driving toward
# the goal than idling to the timeout, while any hazard stays clearly worse than idling or success.
# Keep HAZARD_PENALTY above the largest discounted time penalty left in an attempt (~5.4), or
# crashing on purpose becomes a way to end the time penalty early.
PROGRESS_WEIGHT = 2.0   # per meter closer to the goal
SUCCESS_REWARD = 10.0
HAZARD_PENALTY = 10.0   # boulder, crater, or wall; ends the attempt

class RoverController:
    def __init__(self, robot, *, hazards=None, scene=None, obstacle_specs=(), **kwargs):
        position = robot.data.root_pos_w.torch[:, :2]
        device = position.device

        # Use a basic CNN to encode the camera imagery
        self.cameraEncoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
        ).to(device)

        # Simple linear layer + ReLU to encode the LiDAR points
        self.lidarEncoder = nn.Sequential(
            nn.Linear(360, 32),
            nn.ReLU(),
        ).to(device)

        # Making a basic MLP model
        # Takes in 128 camera features, 32 LiDAR features, 2 current position, 2 goal position
        # Outputs 2 numbers corresponding to target velocity and turn rate
        self.model = nn.Sequential(
            nn.Linear(128+32+2+2, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        ).to(device)

        self.metrics = EpisodeMetrics(position)

        self.value = nn.Sequential(nn.Linear(164, 64), nn.Tanh(), nn.Linear(64, 1)).to(device)
        self.logStd = nn.Parameter(position.new_full((2,), -0.693147))
        self.parameters = [
            *self.cameraEncoder.parameters(), *self.lidarEncoder.parameters(),
            *self.model.parameters(), *self.value.parameters(), self.logStd,
        ]
        self.optimizer = torch.optim.Adam(self.parameters, lr=3e-4)

        self.rollout = []
        self.startArena(robot, hazards=hazards, scene=scene, obstacle_specs=obstacle_specs)

        # Save every ten PPO rollout updates when the launcher supplies a path.
        self.checkpointPath = None
        self.optimizerUpdates = 0
        self.lastLoss = None

    def startArena(self, robot, *, hazards, scene, obstacle_specs=()):
        position = robot.data.root_pos_w.torch[:, :2]
        numRovers = position.shape[0]
        self.scene = scene
        self.hazards = hazards
        self.goalCandidates = goal_candidates(position, scene.rover_obstacles if scene is not None else obstacle_specs)
        self.goals = sample_goals(self.goalCandidates, position)
        self.goalElapsed = position.new_zeros(numRovers)
        self.actionHazards = torch.zeros((numRovers, 3), dtype=torch.bool, device=position.device)
        self.active = torch.ones(numRovers, dtype=torch.bool, device=position.device)
        self.stepsBeforeUpdate = 0
        self.heldCommand = None
        self.startDistanceToGoal = None
        self.pending = None
        self.metrics.start_arena()

    def saveCheckpoint(self, path):
        # Save all trainable modules and Adam state for resuming training.
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpointStem = f"{path.stem}-{self.optimizerUpdates:08d}"
        path = path.with_stem(checkpointStem)
        lastLoss = None if self.lastLoss is None else float(self.lastLoss)
        checkpoint = {
            "camera": self.cameraEncoder.state_dict(),
            "lidar": self.lidarEncoder.state_dict(),
            "model": self.model.state_dict(),
            "value": self.value.state_dict(),
            "log_std": self.logStd.detach(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.optimizerUpdates,
            "last_loss": lastLoss,
        }

        # Publish the new checkpoint only after it is fully written.
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
        try:
            torch.save(checkpoint, temporary)
            # Add a number only when another save already uses this update count.
            copyNumber = 1
            while True:
                try:
                    path.hardlink_to(temporary)
                    break
                except FileExistsError:
                    copyNumber += 1
                    path = path.with_stem(f"{checkpointStem}-{copyNumber}")
        finally:
            temporary.unlink(missing_ok=True)
        lossText = "unavailable" if lastLoss is None else f"{lastLoss:.6g}"
        print(f"Saved checkpoint to {path} (last loss = {lossText})", flush=True)

    def loadCheckpoint(self, path, *, loadOptimizer=True):
        # Load through CPU so a CUDA checkpoint can also open in the CPU viewer.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.cameraEncoder.load_state_dict(checkpoint["camera"])
        self.lidarEncoder.load_state_dict(checkpoint["lidar"])
        self.model.load_state_dict(checkpoint["model"])
        self.optimizerUpdates = checkpoint["updates"]
        self.lastLoss = checkpoint.get("last_loss")  # Older checkpoints omit the loss.
        if "value" in checkpoint:
            self.value.load_state_dict(checkpoint["value"])
            with torch.no_grad():
                self.logStd.copy_(checkpoint["log_std"])
            if loadOptimizer:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
        elif loadOptimizer:
            self.optimizerUpdates = 0
            self.lastLoss = None
            print("Loaded a legacy policy. Starting a fresh PPO optimizer and value function.", flush=True)

    def observe(self, robot, camera, lidar):
        rgb = camera.data.output["rgb"].torch.permute(0, 3, 1, 2).clone()
        lidar = lidar.data
        offsets = lidar.ray_hits_w.torch - lidar.pos_w.torch[:, None, :]
        ranges = torch.linalg.vector_norm(offsets, dim=-1)
        ranges = torch.where(torch.isfinite(ranges), ranges, 3.0).clamp(max=3.0) / 3.0

        position = robot.data.root_pos_w.torch[:, :2]
        dx, dy = (self.goals - position).unbind(dim=-1)
        yaw = robot.data.heading_w.torch
        cosYaw, sinYaw = yaw.cos(), yaw.sin()
        goal = torch.stack((dx * cosYaw + dy * sinYaw, -dx * sinYaw + dy * cosYaw), dim=-1)
        return rgb, ranges, torch.cat((position, goal), dim=-1)

    def policyAndValue(self, observation):
        rgb, ranges, navigation = observation
        features = torch.cat((self.cameraEncoder(rgb.float() / 255.0), self.lidarEncoder(ranges), navigation), dim=-1)
        policy = torch.distributions.Normal(self.model(features), self.logStd.clamp(-3.0, 0.0).exp())
        return policy, self.value(features).squeeze(-1)

    def scoreAction(self, position, distance):
        reached = (distance <= 0.2) & self.active
        boulder, crater, wall = (self.actionHazards & self.active[:, None]).unbind(dim=1)
        obstacle = boulder | wall
        success = reached & ~obstacle & ~crater
        if self.scene is None and not self.model.training:
            # The checkpoint viewer continues from each goal without teleporting.
            self.goals[success] = sample_goals(self.goalCandidates, position[success])
            return torch.ones_like(self.active)

        timePenalty = 0.1 * self.goalElapsed / (self.goalElapsed + 10.0)
        hazard = boulder | wall | crater
        reward = (
            PROGRESS_WEIGHT * (self.startDistanceToGoal - distance)
            + SUCCESS_REWARD * success
            - timePenalty
            - HAZARD_PENALTY * hazard
        )
        timeout = (self.goalElapsed >= EPISODE_SECONDS) & self.active
        done = success | obstacle | crater | timeout
        if self.pending is not None:
            self.rollout.append((*self.pending, reward, done, self.active))
        self.metrics.record(done, success, boulder, wall, crater, timeout, self.goalElapsed)
        self.actionHazards.zero_()
        envIds = done.nonzero().flatten()
        if envIds.numel():
            spawn = reset_rovers(self.scene, envIds) if self.scene is not None else position[envIds]
            self.goals[envIds] = sample_goals(self.goalCandidates, spawn)
            self.goalElapsed[envIds] = 0
        # Give reset rovers one zero-command interval to capture fresh sensors.
        return ~done if self.scene is not None else torch.ones_like(self.active)

    def optimizeRollout(self, nextValue):
        with torch.enable_grad():
            optimize(self, self.rollout, nextValue)
        self.rollout.clear()
        self.metrics.report(self.optimizerUpdates)
        if self.checkpointPath is not None and self.optimizerUpdates % 10 == 0:
            self.saveCheckpoint(self.checkpointPath)

    def finish(self):
        if self.rollout:
            self.optimizeRollout(self.pending[3])
        else:
            self.metrics.report(self.optimizerUpdates)

    @torch.no_grad()
    def update(self, robot, camera, lidar, dt):
        if self.startDistanceToGoal is not None:
            self.goalElapsed += dt * self.active
            if self.hazards is not None:
                self.actionHazards |= self.hazards.sample()
        if self.stepsBeforeUpdate > 0:
            self.stepsBeforeUpdate -= 1
            return self.heldCommand

        position = robot.data.root_pos_w.torch[:, :2]
        distance = torch.linalg.vector_norm(self.goals - position, dim=-1)
        if self.startDistanceToGoal is not None:
            self.active = self.scoreAction(position, distance)

        observation = self.observe(robot, camera, lidar)
        policy, value = self.policyAndValue(observation)
        if len(self.rollout) == ROLLOUT_ACTIONS:
            self.optimizeRollout(value)
            policy, value = self.policyAndValue(observation)

        if self.model.training:
            action = policy.sample()
            self.pending = (observation, action, policy.log_prob(action).sum(dim=-1), value)
        else:
            action = policy.mean

        velocity, yawRate = action.tanh().unbind(dim=-1)
        self.heldCommand = (2 * velocity * self.active, yawRate * self.active)
        self.startDistanceToGoal = torch.linalg.vector_norm(
            self.goals - robot.data.root_pos_w.torch[:, :2], dim=-1
        )
        self.stepsBeforeUpdate = max(1, round(0.1 / dt)) - 1
        return self.heldCommand
