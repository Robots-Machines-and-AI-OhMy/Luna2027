import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn as nn
from Simulation.scene import X_MIN, X_MAX, Y_MIN, Y_MAX

class RoverController:
    def __init__(self, robot, *, hazards=None, **kwargs):
        self.start_xy = robot.data.root_pos_w.torch[:, :2].clone()
        numRovers = self.start_xy.shape[0]
        device = self.start_xy.device

        lowerBound = torch.tensor([X_MIN, Y_MIN], device=device)
        upperBound = torch.tensor([X_MAX, Y_MAX], device=device)
        samples = torch.rand((numRovers, 2), device=device)
        self.goals = lowerBound + samples * (upperBound - lowerBound)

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

        self.goalElapsed = self.start_xy.new_zeros(numRovers)
        self.hazards = hazards
        self.actionHazards = torch.zeros((numRovers, 2), dtype=torch.bool, device=device)

        # Initialize the optimizer to train the model
        self.optimizer = torch.optim.Adam(
            [*self.cameraEncoder.parameters(), *self.lidarEncoder.parameters(), *self.model.parameters()],
            lr=1e-4
        )

        self.stepsBeforeUpdate = 0
        self.heldCommand = None
        self.startDistanceToGoal = None
        self.actionLogProb = None

        # Save every 1,000 optimizer updates when the launcher supplies a path.
        self.checkpointPath = None
        self.optimizerUpdates = 0
        self.lastLoss = None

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
        if loadOptimizer:
            self.optimizer.load_state_dict(checkpoint["optimizer"])

    def update(self, robot, camera, lidar, dt):
        if self.startDistanceToGoal is not None:
            self.goalElapsed += dt
            if self.hazards is not None and self.actionLogProb is not None:
                # Keep contacts from every physics step until the held action is scored.
                self.actionHazards |= self.hazards.sample()
        if self.stepsBeforeUpdate > 0:
            self.stepsBeforeUpdate -= 1
            return self.heldCommand

        position = robot.data.root_pos_w.torch[:, :2]
        goalOffset = self.goals - position
        distanceToGoalNormed = torch.linalg.vector_norm(goalOffset, dim=-1)

        # Both training and viewing advance the goal after a completed command.
        if self.startDistanceToGoal is not None:
            reached = distanceToGoalNormed <= 0.2 # Consider reached if within 20cm

            if self.actionLogProb is not None:
                # The cost grows with simulated time and reaches half its limit at 10 seconds.
                timePenalty = 0.1 * self.goalElapsed / (self.goalElapsed + 10.0)
                progress = self.startDistanceToGoal - distanceToGoalNormed
                obstacleHit, inCrater = self.actionHazards.unbind(dim=1)
                reward = progress + 2 * reached - timePenalty - 5 * obstacleHit - 8 * inCrater
                self.actionHazards.zero_()
                loss = -(self.actionLogProb * reward).mean()

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # Count completed training updates for periodic checkpoint saves.
                self.optimizerUpdates += 1
                # Keep the loss detached and convert it to a number only when saving.
                self.lastLoss = loss.detach()
                if self.checkpointPath is not None and self.optimizerUpdates % 1000 == 0:
                    self.saveCheckpoint(self.checkpointPath)

            if reached.any():
                # Set new goal for any rovers that have reached goal
                # Keep the bounds on the same device as the rover batch during CUDA training.
                lowerBound = position.new_tensor([X_MIN, Y_MIN])
                upperBound = position.new_tensor([X_MAX, Y_MAX])
                self.goals[reached] = lowerBound + torch.rand_like(self.goals[reached]) * (upperBound - lowerBound)
                self.goalElapsed[reached] = 0.0

                # Update distance to goals
                goalOffset = self.goals - position
                distanceToGoalNormed = torch.linalg.vector_norm(goalOffset, dim=-1)

        # Get positon and RGB


        rgb = camera.data.output["rgb"].torch
        cameraFeatures = self.cameraEncoder(rgb.permute(0, 3, 1, 2).float() / 255.0)

        # Measure each hit relative to the LiDAR origin.
        lidar = lidar.data
        lidarOffsets = lidar.ray_hits_w.torch - lidar.pos_w.torch[:, None, :]
        ranges = torch.linalg.norm(lidarOffsets, dim=-1)
        ranges = torch.where(torch.isfinite(ranges), ranges, 3.0)
        lidarFeatures = self.lidarEncoder(ranges.clamp(max=3.0) / 3.0)

        yaw = robot.data.heading_w.torch
        dx, dy = goalOffset.unbind(dim=-1)
        cosYaw, sinYaw = yaw.cos(), yaw.sin()

        goalForward = dx * cosYaw + dy * sinYaw
        goalLeft = -dx * sinYaw + dy * cosYaw
        goal = torch.stack((goalForward, goalLeft), dim=-1)

        inputs = torch.cat((cameraFeatures, lidarFeatures, position, goal), dim=-1)

        actionMean = self.model(inputs)
        if self.model.training:
            # Sample exploratory actions during training and keep their log probabilities.
            policy = torch.distributions.Normal(actionMean, 0.5)
            rawAction = policy.sample()
            self.actionLogProb = policy.log_prob(rawAction).sum(dim=-1)
        else:
            # The viewer drives with the saved policy's mean action.
            rawAction = actionMean
            self.actionLogProb = None

        velocity = 2 * rawAction[:, 0].tanh() # Bound velocity to [-2, 2] m/s
        yawRate = 1 * rawAction[:, 1].tanh() # Bound yaw rate to [-1, 1] rad/s

        self.heldCommand = (velocity, yawRate)
        self.startDistanceToGoal = distanceToGoalNormed

        # Make it use the same action for 0.1 seconds
        self.stepsBeforeUpdate = max(1, round(0.1/dt)) - 1
        return self.heldCommand
