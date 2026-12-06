from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn as nn
from .localmap import MAP_CHANNELS, MAP_WINDOW, LocalMaps
from .episodes import EPISODE_SECONDS, EpisodeMetrics, goal_candidates, reset_rovers, sample_goals
from .ppo import ROLLOUT_ACTIONS, optimize
from Simulation.runRover import TRACK_WIDTH
from Simulation.scene import ZED_MAX_DEPTH, ZED_MIN_DEPTH

''' Reward per 0.1 s decision. Balanced so a hazard-blind rover still does better driving toward the goal than idling
to the timeout, while any hazard stays clearly worse than idling or success. Keep HAZARD_PENALTY above the largest
discounted time penalty left in an attempt (~5.4), or crashing on purpose becomes a way to end the time penalty
early.'''

PROGRESS_WEIGHT = 2.0   # per meter closer to the goal
SUCCESS_REWARD = 10.0
HAZARD_PENALTY = 10.0   # boulder, crater, or wall; ends the attempt
# A hazard also takes back the progress reward earned on the current leg (toward the current goal), so driving
# most of the way and then crashing is worth no more than crashing at once. Only gains are taken back.
# Reaching a goal does not end the attempt: the rover is given another goal from where it stopped and keeps its map.

# The local map is built from the full 336x188 depth, but the networks get the image pooled to 168x94. Every frame of the
# rollout is stored on the GPU and every one passes through two encoders; at full size a 64-world run overfilled 16 GB
# and spilled into system RAM, ~20x slower.
CAMERA_POOL = 2

# The camera encoder ends in 16 channels max-pooled to a 4x7 grid (rows top to bottom, columns left to right).
CAMERA_CHANNELS = 16
CAMERA_GRID = (4, 7)
CAMERA_FEATURES = CAMERA_CHANNELS * CAMERA_GRID[0] * CAMERA_GRID[1]

# The local map window (see localmap.py) is reduced to 8 channels on a 32x32 grid, each cell 0.2 m of ground, kept in
# place rather than pooled so the head knows where around the rover each obstacle is. At 0.8 m, wider than the rover's
# clearance to anything, rovers clipped obstacles with their sides that had been in their map for seconds.
MAP_FEATURE_CHANNELS = 8
MAP_GRID = MAP_WINDOW // 4
MAP_FEATURES = MAP_FEATURE_CHANNELS * MAP_GRID * MAP_GRID

# Depth is encoded linearly from the ZED's 0.3 m minimum (1) to this distance (1/255); farther reads 1/255 too, and no
# depth (too close, past the ZED's 20 m, or sky) reads 0 as on the real camera. The previous inverse-depth encoding
# packed everything past ~1.5 m into a few levels, so a boulder at 2 m differed from the ground behind it by ~6 of 255;
# linear keeps the same resolution throughout, and it is stored as a 16-bit float (a few mm) rather than 8-bit (1.8 cm).
DEPTH_ENCODE_FAR = 5.0  # meters

# Each side's wheels run from full reverse to full forward at this rim speed (m/s). The policy's two outputs are mixed
# into left and right (forward - turn, forward + turn), scaled down together when they would exceed it, so full turn
# alone spins the rover in place: one side full forward, the other full reverse. Before, full turn asked for only
# +-0.27 m/s of wheel difference and, with the wheels skidding sideways, the rover turned at 0.07-0.4 rad/s.
# The simulated rover tops out near 1 m/s straight ahead whatever it is asked for.
MAX_WHEEL_SPEED = 1.0

# Pre-tanh action noise range: std from 0.05 to 1.
LOG_STD_MIN, LOG_STD_MAX = -3.0, 0.0

''' The position input is reported in a map frame with a random origin and heading, drawn again for every attempt
(like a localization system started from a different spot each run). All rovers share one layout for 20 updates at a
time, so true arena coordinates let a network learn "hazards are at (x, y) here" instead of looking. A random frame
keeps position an absolute input without that shortcut; the goal is given relative to the rover, so it is unaffected.
The hidden walls can no longer be located from position either, which suits the unbounded real-world setting.'''
MAP_FRAME_OFFSET = 5.0  # meters; the frame origin moves up to this far along each axis

# Navigation input: position (2), direction to the goal as a unit vector in the body frame (2), distance to the goal,
# and that distance capped at GOAL_NEAR, all near unit scale. Given as a vector in meters, the goal shrank to nothing
# just where the rover had to steer most precisely, and rovers rocked in place half a meter from it until time ran out.
NAVIGATION_FEATURES = 6
POSITION_SCALE = 0.1   # per meter
DISTANCE_SCALE = 0.2   # per meter
GOAL_NEAR = 1.0        # meters


def navigation_features(mapPosition, goal):
    distance = torch.linalg.vector_norm(goal, dim=-1, keepdim=True)
    return torch.cat((
        mapPosition * POSITION_SCALE, goal / distance.clamp_min(1e-3),
        distance * DISTANCE_SCALE, distance.clamp(max=GOAL_NEAR) / GOAL_NEAR,
    ), dim=-1)


def camera_input(rgb, depth):
    # Stored rgb (uint8) and depth (16-bit float) as one 0-1 float image
    return torch.cat((rgb.float() / 255.0, depth.float()), dim=1)


def _camera_encoder():
    # Strided CNN over the camera imagery: RGB plus a depth channel (see observe). Each output cell sees a ~33 px patch,
    # enough to take in a whole boulder or crater rim at range, and max pooling to a grid keeps both the strongest
    # response and roughly where in the view it is. The old encoder (two 3x3 convs, then an average over each quarter
    # of the image) diluted an obstacle covering 1-2% of the frame to a few percent of a feature.
    return nn.Sequential(
        nn.Conv2d(4, 16, kernel_size=5, stride=2, padding=2),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, CAMERA_CHANNELS, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveMaxPool2d(CAMERA_GRID),
        nn.Flatten(),
    )


def _map_encoder():
    return nn.Sequential(
        nn.Conv2d(MAP_CHANNELS, 16, kernel_size=5, stride=2, padding=2),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, MAP_FEATURE_CHANNELS, kernel_size=1),
        nn.ReLU(),
        nn.Flatten(),
    )


class RoverController:
    # Checkpoint key of each network attribute
    CHECKPOINT_MODULES = {
        "camera": "cameraEncoder", "value_camera": "valueEncoder", "map": "mapEncoder",
        "value_map": "valueMapEncoder", "model": "model", "value": "value",
    }

    def __init__(self, robot, *, hazards=None, scene=None, obstacle_specs=(), **kwargs):
        position = robot.data.root_pos_w.torch[:, :2]
        device = position.device

        # The policy and the value function each get their own camera encoder. Shared, the value loss
        # (whose gradient was ~70x the policy's) decided what the camera features meant, and those
        # features tracked position and goal distance instead of obstacles.
        self.cameraEncoder = _camera_encoder().to(device)
        self.valueEncoder = _camera_encoder().to(device)
        self.mapEncoder = _map_encoder().to(device)
        self.valueMapEncoder = _map_encoder().to(device)

        # Making a basic MLP model
        # Takes in the camera features (color and depth), the local map features, and the navigation features
        # Outputs 2 numbers corresponding to forward and turn, mixed into left and right wheel speeds (see update)
        self.model = nn.Sequential(
            nn.Linear(CAMERA_FEATURES + MAP_FEATURES + NAVIGATION_FEATURES, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        ).to(device)
        # Start with near-zero outputs: otherwise the first Adam steps on this many inputs move the policy past PPO's
        # KL limit, and updates stop after one or two of their planned steps.
        with torch.no_grad():
            self.model[-1].weight.mul_(0.01)
            self.model[-1].bias.zero_()

        self.metrics = EpisodeMetrics(position)

        self.value = nn.Sequential(
            nn.Linear(CAMERA_FEATURES + MAP_FEATURES + NAVIGATION_FEATURES, 256), nn.Tanh(),
            nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1),
        ).to(device)
        self.logStd = nn.Parameter(position.new_full((2,), -0.693147))
        # Every module, for the launchers to switch between training and evaluation
        self.networks = (self.cameraEncoder, self.mapEncoder, self.model, self.valueEncoder, self.valueMapEncoder, self.value)
        self.policyParameters = [
            *self.cameraEncoder.parameters(), *self.mapEncoder.parameters(), *self.model.parameters(), self.logStd,
        ]
        self.valueParameters = [
            *self.value.parameters(), *self.valueEncoder.parameters(), *self.valueMapEncoder.parameters(),
        ]
        self.parameters = [*self.policyParameters, *self.valueParameters]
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
        self.active = torch.ones(numRovers, dtype=torch.bool, device=position.device)
        if scene is not None:
            # Random start pose for the first attempt too; like any reset, the rovers then hold one
            # zero-command interval so the sensors see the new pose before the first scored decision.
            position = reset_rovers(scene, torch.arange(numRovers, device=position.device))
            self.active.zero_()
        self.goals = sample_goals(self.goalCandidates, position)
        self.legStartDistance = torch.linalg.vector_norm(self.goals - position, dim=-1)
        # Every rover starts with an empty map of its own: nothing is known before its camera sees it.
        self.localMaps = LocalMaps(numRovers, position.device)
        self.origins = scene.env_origins[:, :2] if scene is not None else position.new_zeros((numRovers, 2))
        self.frameAngle = position.new_zeros(numRovers)
        self.frameOffset = position.new_zeros((numRovers, 2))
        self.sampleMapFrames(torch.arange(numRovers, device=position.device))
        self.goalElapsed = position.new_zeros(numRovers)
        self.actionHazards = torch.zeros((numRovers, 3), dtype=torch.bool, device=position.device)
        self.stepsBeforeUpdate = 0
        self.heldCommand = None
        self.startDistanceToGoal = None
        self.pending = None
        self.metrics.start_arena()

    def sampleMapFrames(self, envIds):
        self.frameAngle[envIds] = torch.empty_like(self.frameAngle[envIds]).uniform_(-torch.pi, torch.pi)
        self.frameOffset[envIds] = torch.empty_like(self.frameOffset[envIds]).uniform_(-MAP_FRAME_OFFSET, MAP_FRAME_OFFSET)

    def saveCheckpoint(self, path):
        # Save all trainable modules and Adam state for resuming training.
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpointStem = f"{path.stem}-{self.optimizerUpdates:08d}"
        path = path.with_stem(checkpointStem)
        lastLoss = None if self.lastLoss is None else float(self.lastLoss)
        checkpoint = {
            **{key: getattr(self, name).state_dict() for key, name in self.CHECKPOINT_MODULES.items()},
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
        try:
            self.cameraEncoder.load_state_dict(checkpoint["camera"])
            self.valueEncoder.load_state_dict(checkpoint["value_camera"])
            self.mapEncoder.load_state_dict(checkpoint["map"])
            self.valueMapEncoder.load_state_dict(checkpoint["value_map"])
            self.model.load_state_dict(checkpoint["model"])
        except (RuntimeError, KeyError):
            raise ValueError(
                f"{path} is not a checkpoint of this MLP: it is a transformer checkpoint (use the transformer backend)"
                " or predates the 5 cm map and goal-direction input (train a new one)"
            ) from None
        self.value.load_state_dict(checkpoint["value"])
        with torch.no_grad():
            self.logStd.copy_(checkpoint["log_std"])
        self.clampLogStd()
        self.optimizerUpdates = checkpoint["updates"]
        self.lastLoss = checkpoint.get("last_loss")
        if loadOptimizer:
            self.optimizer.load_state_dict(checkpoint["optimizer"])

    def observe(self, robot, camera):
        rgb = camera.data.output["rgb"].torch.permute(0, 3, 1, 2)
        # Depth encoded linearly, near bright (see DEPTH_ENCODE_FAR). Like the ZED, too close, too far, or no
        # surface (sky) reads 0.
        depth = camera.data.output["distance_to_image_plane"].torch.permute(0, 3, 1, 2)
        valid = torch.isfinite(depth) & (depth >= ZED_MIN_DEPTH) & (depth <= ZED_MAX_DEPTH)
        nearness = 1 - (depth.clamp(ZED_MIN_DEPTH, DEPTH_ENCODE_FAR) - ZED_MIN_DEPTH) / (DEPTH_ENCODE_FAR - ZED_MIN_DEPTH)
        encoded = torch.where(valid, (1 + 254 * nearness) / 255, 0.0)
        # Pool for the networks: average color, and the nearest depth so small obstacles stay distinct.
        rgb = nn.functional.avg_pool2d(rgb.float(), CAMERA_POOL).round().to(torch.uint8)
        encoded = nn.functional.max_pool2d(encoded, CAMERA_POOL).half()

        position = robot.data.root_pos_w.torch[:, :2]
        yaw = robot.data.heading_w.torch
        # Add this frame to each rover's own map. Rovers just reset are left out: their camera still shows the
        # pose they were taken from.
        self.localMaps.integrate(camera, torch.where(valid, depth, 0.0)[:, 0], self.origins, self.active)
        localMap = self.localMaps.window(position, yaw, self.origins)

        dx, dy = (self.goals - position).unbind(dim=-1)
        cosYaw, sinYaw = yaw.cos(), yaw.sin()
        goal = torch.stack((dx * cosYaw + dy * sinYaw, -dx * sinYaw + dy * cosYaw), dim=-1)
        # Position in this attempt's map frame (see MAP_FRAME_OFFSET)
        cosFrame, sinFrame = self.frameAngle.cos(), self.frameAngle.sin()
        x, y = position.unbind(dim=-1)
        mapPosition = torch.stack((x * cosFrame - y * sinFrame, x * sinFrame + y * cosFrame), dim=-1) + self.frameOffset
        return rgb, encoded, localMap, navigation_features(mapPosition, goal)

    def policyAndValue(self, observation):
        rgb, depth, localMap, navigation = observation
        image = camera_input(rgb, depth)
        localMap = localMap.float() / 255.0
        features = torch.cat((self.cameraEncoder(image), self.mapEncoder(localMap), navigation), dim=-1)
        valueFeatures = torch.cat((self.valueEncoder(image), self.valueMapEncoder(localMap), navigation), dim=-1)
        # logStd is kept in range after each optimizer step (clampLogStd), not here: clamping in the
        # forward pass zeroes its gradient once it reaches a bound, freezing exploration for good.
        policy = torch.distributions.Normal(self.model(features), self.logStd.exp())
        return policy, self.value(valueFeatures).squeeze(-1)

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
        legProgress = (self.legStartDistance - distance).clamp(min=0)
        reward = (
            PROGRESS_WEIGHT * (self.startDistanceToGoal - distance)
            + SUCCESS_REWARD * success
            - timePenalty
            - (HAZARD_PENALTY + PROGRESS_WEIGHT * legProgress) * hazard
        )
        # Success is not an ending: the rover carries on toward a new goal. Hazards end the attempt; so does
        # spending 30 s on one goal.
        timeout = (self.goalElapsed >= EPISODE_SECONDS) & self.active & ~success
        done = obstacle | crater | timeout
        if self.pending is not None:
            # A timeout only interrupts the attempt; the rover could have kept going. Add the value it
            # still expected (that of the state it just acted from) so PPO does not learn that the
            # world ends at 30 s. Hazards are real endings and get nothing more.
            truncated = timeout & ~(obstacle | crater)
            reward = reward + 0.99 * truncated * self.pending[3]
            self.rollout.append((*self.pending, reward, done, self.active))
        # Each goal reached or missed counts as an attempt.
        self.metrics.record(done | success, success, boulder, wall, crater, timeout, self.goalElapsed)
        self.actionHazards.zero_()
        envIds = success.nonzero().flatten()
        if envIds.numel():
            # Next goal from where the rover stopped; its map and map frame carry on.
            self.goals[envIds] = sample_goals(self.goalCandidates, position[envIds])
            self.legStartDistance[envIds] = torch.linalg.vector_norm(self.goals[envIds] - position[envIds], dim=-1)
            self.goalElapsed[envIds] = 0
        envIds = done.nonzero().flatten()
        if envIds.numel():
            spawn = reset_rovers(self.scene, envIds) if self.scene is not None else position[envIds]
            self.goals[envIds] = sample_goals(self.goalCandidates, spawn)
            self.legStartDistance[envIds] = torch.linalg.vector_norm(self.goals[envIds] - spawn, dim=-1)
            self.goalElapsed[envIds] = 0
            self.sampleMapFrames(envIds)
            self.localMaps.clear(envIds)
        # Give reset rovers one zero-command interval to capture fresh sensors.
        return ~done if self.scene is not None else torch.ones_like(self.active)

    def optimizeRollout(self, nextValue):
        with torch.enable_grad():
            optimize(self, self.rollout, nextValue)
        self.rollout.clear()
        steps, plannedSteps, kl, clipped = self.lastUpdateStats
        self.metrics.report(self.optimizerUpdates, f"steps {steps}/{plannedSteps} | KL {float(kl):.4f} | clipped {float(clipped):5.1%}")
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

        # Mix forward and turn into left and right wheel speeds (see MAX_WHEEL_SPEED), then express them as the
        # body velocity and turn rate the simulator's differential drive expects; it turns them back into exactly
        # these wheel speeds.
        forward, turn = action.tanh().unbind(dim=-1)
        scale = (forward.abs() + turn.abs()).clamp(min=1.0)
        left, right = (forward - turn) / scale, (forward + turn) / scale
        velocity = MAX_WHEEL_SPEED * (left + right) / 2
        yawRate = MAX_WHEEL_SPEED * (right - left) / TRACK_WIDTH
        self.heldCommand = (velocity * self.active, yawRate * self.active)
        self.startDistanceToGoal = torch.linalg.vector_norm(
            self.goals - robot.data.root_pos_w.torch[:, :2], dim=-1
        )
        self.stepsBeforeUpdate = max(1, round(0.1 / dt)) - 1
        return self.heldCommand
