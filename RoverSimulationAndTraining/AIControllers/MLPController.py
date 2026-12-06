from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn as nn
from .episodes import EPISODE_SECONDS, EpisodeMetrics, goal_candidates, reset_rovers, sample_goals
from .ppo import ROLLOUT_ACTIONS, optimize
from Simulation.scene import ZED_MAX_DEPTH, ZED_MIN_DEPTH

PROGRESS_WEIGHT = 2.0   # per meter closer to the goal
SUCCESS_REWARD = 10.0
HAZARD_PENALTY = 10.0   # boulder, crater, or wall; ends the attempt

# The camera encoder ends in 32 channels pooled to 2x2.
CAMERA_FEATURES = 128
DEPTH_LEVELS = 32_767  # Largest positive int16 value; supports PPO's tensor indexing.

# Pre-tanh action noise range: std from 0.05 to 1.
LOG_STD_MIN, LOG_STD_MAX = -3.0, 0.0

class RoverController:
    def __init__(self, robot, *, hazards=None, scene=None, obstacle_specs=(), **kwargs):
        position = robot.data.root_pos_w.torch[:, :2]
        device = position.device

        # Use a basic CNN to encode the camera imagery: RGB plus a depth channel (see observe)
        self.cameraEncoder = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
        ).to(device)

        # Making a basic MLP model
        # Takes in 128 camera features (color and depth), 2 current position, 2 goal position
        # Outputs 2 numbers corresponding to target velocity and turn rate
        self.model = nn.Sequential(
            nn.Linear(CAMERA_FEATURES + 2 + 2, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        ).to(device)

        self.metrics = EpisodeMetrics(position)

        self.value = nn.Sequential(nn.Linear(CAMERA_FEATURES + 2 + 2, 64), nn.Tanh(), nn.Linear(64, 1)).to(device)
        self.logStd = nn.Parameter(position.new_full((2,), -0.693147))
        self.parameters = [
            *self.cameraEncoder.parameters(),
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
        layouts = getattr(scene, "rover_layouts", None)
        self.layoutOffsets = None
        if layouts is None:
            self.goalCandidates = goal_candidates(position, scene.rover_obstacles if scene is not None else obstacle_specs)
        else:
            self.layoutOffsets = position.new_tensor([origin for origin, _ in layouts])
            self.layoutCandidates = [goal_candidates(position, obstacles) for _, obstacles in layouts]
            self.layoutIds = torch.arange(numRovers, device=position.device)
        self.goals = torch.empty_like(position)
        self.active = torch.ones(numRovers, dtype=torch.bool, device=position.device)
        if scene is not None:
            # Random start pose for the first attempt too; like any reset, the rovers then hold one
            # zero-command interval so the sensors see the new pose before the first scored decision.
            self.resetAttempts(torch.arange(numRovers, device=position.device), position)
            self.active.zero_()
        else:
            self.goals = sample_goals(self.goalCandidates, position)
        self.goalElapsed = position.new_zeros(numRovers)
        self.actionHazards = torch.zeros((numRovers, 3), dtype=torch.bool, device=position.device)
        self.stepsBeforeUpdate = 0
        self.heldCommand = None
        self.startDistanceToGoal = None
        self.pending = None
        self.metrics.start_arena()

    def resetAttempts(self, envIds, position):
        if self.layoutOffsets is None:
            spawn = reset_rovers(self.scene, envIds) if self.scene is not None else position[envIds]
            self.goals[envIds] = sample_goals(self.goalCandidates, spawn)
            return

        layoutIds = self.layoutIds[envIds]
        offsets = self.layoutOffsets[layoutIds]
        spawn = reset_rovers(self.scene, envIds, arena_offsets=offsets)
        localSpawns = spawn - offsets
        goals = torch.cat([
            sample_goals(self.layoutCandidates[layoutId], localSpawns[index:index + 1])
            for index, layoutId in enumerate(layoutIds.tolist())
        ])
        self.goals[envIds] = goals + offsets

    def saveCheckpoint(self, path):
        # Save all trainable modules and Adam state for resuming training.
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpointStem = f"{path.stem}-{self.optimizerUpdates:08d}"
        path = path.with_stem(checkpointStem)
        lastLoss = None if self.lastLoss is None else float(self.lastLoss)
        checkpoint = {
            "camera": self.cameraEncoder.state_dict(),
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
        # Checkpoints from before the depth channel have a 3-channel first layer. Start the depth
        # weights at zero so the loaded policy behaves as before until it learns to use depth.
        firstConv = checkpoint["camera"]["0.weight"]
        addDepth = firstConv.shape[1] == 3
        if addDepth:
            checkpoint["camera"]["0.weight"] = torch.cat((firstConv, firstConv.new_zeros(firstConv[:, :1].shape)), dim=1)
        self.cameraEncoder.load_state_dict(checkpoint["camera"])
        # Checkpoints from before the LiDAR was removed fed its features in after the camera's.
        # Drop those input columns, folding the encoder's output for an empty scan (every ray at
        # max range, almost all it ever saw) into the bias so the policy acts as it did then.
        dropLidar = "lidar" in checkpoint
        if dropLidar:
            lidarWeight, lidarBias = checkpoint["lidar"]["0.weight"], checkpoint["lidar"]["0.bias"]
            lidarFeatures = lidarWeight.shape[0]
            emptyScan = (lidarWeight.sum(dim=1) + lidarBias).relu()
            lidarColumns = slice(CAMERA_FEATURES, CAMERA_FEATURES + lidarFeatures)
            keep = torch.cat((torch.arange(CAMERA_FEATURES), torch.arange(CAMERA_FEATURES + lidarFeatures, CAMERA_FEATURES + lidarFeatures + 4)))
            for key in ("model", "value"):
                if key in checkpoint:
                    weight = checkpoint[key]["0.weight"]
                    checkpoint[key]["0.bias"] = checkpoint[key]["0.bias"] + weight[:, lidarColumns] @ emptyScan
                    checkpoint[key]["0.weight"] = weight[:, keep]
        self.model.load_state_dict(checkpoint["model"])
        self.optimizerUpdates = checkpoint["updates"]
        self.lastLoss = checkpoint.get("last_loss")  # Older checkpoints omit the loss.
        if "value" in checkpoint:
            self.value.load_state_dict(checkpoint["value"])
            with torch.no_grad():
                self.logStd.copy_(checkpoint["log_std"])
            self.clampLogStd()  # Older checkpoints may sit just past a bound.
            if loadOptimizer:
                optimizerState = checkpoint["optimizer"]
                if addDepth:
                    # Parameter 0 is that first layer's weight; pad its Adam moments the same way.
                    moments = optimizerState["state"].get(0, {})
                    for key in ("exp_avg", "exp_avg_sq"):
                        if key in moments:
                            moments[key] = torch.cat((moments[key], moments[key].new_zeros(moments[key][:, :1].shape)), dim=1)
                if dropLidar:
                    optimizerState = self.withoutLidarState(optimizerState, len(checkpoint["lidar"]), keep)
                self.optimizer.load_state_dict(optimizerState)
        elif loadOptimizer:
            self.optimizerUpdates = 0
            self.lastLoss = None
            print("Loaded a legacy policy. Starting a fresh PPO optimizer and value function.", flush=True)

    def withoutLidarState(self, optimizerState, lidarParameters, keep):
        # Old parameter order: camera, LiDAR encoder, policy, value, logStd. Remove the LiDAR entries,
        # renumber the rest, and drop the LiDAR columns from the first policy and value layers' moments.
        cameraParameters = len(list(self.cameraEncoder.parameters()))
        firstLayers = (cameraParameters, cameraParameters + len(list(self.model.parameters())))
        state = {}
        for index, moments in optimizerState["state"].items():
            if cameraParameters <= index < cameraParameters + lidarParameters:
                continue
            index = index if index < cameraParameters else index - lidarParameters
            if index in firstLayers:
                moments = {k: v[:, keep] if torch.is_tensor(v) and v.dim() == 2 else v for k, v in moments.items()}
            state[index] = moments
        optimizerState["state"] = state
        optimizerState["param_groups"][0]["params"] = list(range(len(self.parameters)))
        return optimizerState

    def observe(self, robot, camera):
        rgb = camera.data.output["rgb"].torch.permute(0, 3, 1, 2)
        # Store inverse depth at 15-bit precision. Invalid depth reads zero.
        depth = camera.data.output["distance_to_image_plane"].torch.permute(0, 3, 1, 2)
        valid = torch.isfinite(depth) & (depth >= ZED_MIN_DEPTH) & (depth <= ZED_MAX_DEPTH)
        inverse = torch.where(valid, ZED_MIN_DEPTH / depth.clamp(min=ZED_MIN_DEPTH), 0.0)
        image = torch.cat((rgb.to(torch.int16), (inverse * DEPTH_LEVELS).round().to(torch.int16)), dim=1)

        position = robot.data.root_pos_w.torch[:, :2]
        dx, dy = (self.goals - position).unbind(dim=-1)
        yaw = robot.data.heading_w.torch
        cosYaw, sinYaw = yaw.cos(), yaw.sin()
        goal = torch.stack((dx * cosYaw + dy * sinYaw, -dx * sinYaw + dy * cosYaw), dim=-1)
        localPosition = position if self.layoutOffsets is None else position - self.layoutOffsets[self.layoutIds]
        return image, torch.cat((localPosition, goal), dim=-1)

    def policyAndValue(self, observation):
        image, navigation = observation
        features = torch.cat((self.cameraEncoder(self.normalizeImage(image)), navigation), dim=-1)
        # logStd is kept in range after each optimizer step (clampLogStd), not here: clamping in the
        # forward pass zeroes its gradient once it reaches a bound, freezing exploration for good.
        policy = torch.distributions.Normal(self.model(features), self.logStd.exp())
        return policy, self.value(features).squeeze(-1)

    @staticmethod
    def normalizeImage(image):
        normalized = image.float()
        normalized[:, :3].div_(255.0)
        normalized[:, 3:].div_(DEPTH_LEVELS)
        return normalized

    @torch.no_grad()
    def clampLogStd(self):
        self.logStd.clamp_(LOG_STD_MIN, LOG_STD_MAX)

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
        # Bound attempts during checkpoint evaluation. Training ends them on events.
        timeout = (self.goalElapsed >= EPISODE_SECONDS) & self.active & (not self.model.training)
        done = success | hazard | timeout
        if self.pending is not None:
            self.rollout.append((*self.pending, reward, done, self.active))
        self.metrics.record(done, success, boulder, wall, crater, timeout, self.goalElapsed)
        self.actionHazards.zero_()
        envIds = done.nonzero().flatten()
        if envIds.numel():
            if self.layoutOffsets is not None:
                count = self.layoutIds.numel()
                self.layoutIds[envIds] = (self.layoutIds[envIds] + count) % (2 * count)
            self.resetAttempts(envIds, position)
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
    def update(self, robot, camera, dt):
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

        observation = self.observe(robot, camera)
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
