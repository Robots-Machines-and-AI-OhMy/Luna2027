import torch
import torch.nn as nn
from .episodes import EpisodeMetrics
from .localmap import MAP_CHANNELS, MAP_WINDOW
from .MLPController import CAMERA_POOL, NAVIGATION_FEATURES, RoverController as MLPRoverController, camera_input
from Simulation.scene import ZED_HEIGHT, ZED_WIDTH

TOKEN_FEATURES = 64     # width of every token
ATTENTION_HEADS = 4
TRANSFORMER_LAYERS = 2
# Lower than the MLP's 3e-4: at that rate a single Adam step moved the fresh transformer's policy past PPO's KL
# limit, so updates stopped after one or two of their planned steps.
LEARNING_RATE = 1e-4


def _strided(size, layers=3):
    # Output size of the stem's stride-2, padding-1, kernel-3 convolutions.
    for _ in range(layers):
        size = (size + 1) // 2
    return size


# The networks' 168x94 image becomes a 21x12 grid of patch tokens, each covering 8x8 pixels.
PATCH_ROWS, PATCH_COLUMNS = _strided(ZED_HEIGHT // CAMERA_POOL), _strided(ZED_WIDTH // CAMERA_POOL)
# The 128x128 local map window becomes a 16x16 grid of map tokens, each covering 0.4 m of ground.
MAP_TOKENS = _strided(MAP_WINDOW) ** 2


class ObservationTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        # Conv stem: RGB + depth down to one token per 8x8 pixel patch
        self.stem = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, TOKEN_FEATURES, kernel_size=3, stride=2, padding=1),
        )
        # Normalize every patch token. Raw, they were ~4x the navigation token's size and over 90% the same
        # in every image, so what actually differed between images was a small part of the input.
        self.patchNorm = nn.LayerNorm(TOKEN_FEATURES)
        # Same kind of stem over the local map window (seen, raised, sunken)
        self.mapStem = nn.Sequential(
            nn.Conv2d(MAP_CHANNELS, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, TOKEN_FEATURES, kernel_size=3, stride=2, padding=1),
        )
        self.mapNorm = nn.LayerNorm(TOKEN_FEATURES)
        # Position and goal (see navigation_features), normalized to the same scale as the patches
        self.navigation = nn.Linear(NAVIGATION_FEATURES, TOKEN_FEATURES)
        self.navigationNorm = nn.LayerNorm(TOKEN_FEATURES)
        # Learned position of each token: the navigation token, the image patches row by row, then the map cells
        self.position = nn.Parameter(torch.zeros(1, 1 + PATCH_ROWS * PATCH_COLUMNS + MAP_TOKENS, TOKEN_FEATURES))
        nn.init.trunc_normal_(self.position, std=0.02)
        # Pre-norm layers train more stably at PPO's learning rate. No dropout: the rollout's
        # sampled actions must come from the same network the update evaluates.
        layer = nn.TransformerEncoderLayer(
            TOKEN_FEATURES, ATTENTION_HEADS, dim_feedforward=2 * TOKEN_FEATURES, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, TRANSFORMER_LAYERS, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(TOKEN_FEATURES)

    def forward(self, image, localMap, navigation):
        # Half precision (on the GPU) roughly halves the update's memory, which otherwise nearly fills 16 GB.
        with torch.autocast(image.device.type, dtype=torch.bfloat16, enabled=image.is_cuda):
            token = self.navigationToken(image, localMap, navigation)
        return self.norm(token.float())

    def navigationToken(self, image, localMap, navigation):
        # Center the 0-1 inputs so the stems see signed input rather than a large constant offset.
        patches = self.patchNorm(self.stem(2 * image - 1).flatten(2).transpose(1, 2))
        mapCells = self.mapNorm(self.mapStem(2 * localMap - 1).flatten(2).transpose(1, 2))
        token = self.navigationNorm(self.navigation(navigation))
        tokens = torch.cat((token.unsqueeze(1), patches, mapCells), dim=1) + self.position
        return self.transformer(tokens)[:, 0]


class RoverController(MLPRoverController):
    # The map stem is part of each ObservationTransformer, so there is no separate map encoder.
    CHECKPOINT_MODULES = {"camera": "cameraEncoder", "value_camera": "valueEncoder", "model": "model", "value": "value"}

    def __init__(self, robot, *, hazards=None, scene=None, obstacle_specs=(), **kwargs):
        position = robot.data.root_pos_w.torch[:, :2]
        device = position.device

        # Named cameraEncoder, model, and value like the MLP's so the launchers and the shared
        # update code treat both alike. Here the encoder also takes the local map and the navigation input.
        # As in the MLP, the value function has its own encoder so its loss does not shape the policy's features.
        self.cameraEncoder = ObservationTransformer().to(device)
        self.valueEncoder = ObservationTransformer().to(device)

        # Outputs 2 numbers corresponding to forward and turn, mixed into left and right wheel speeds (see MLPController)
        self.model = nn.Sequential(
            nn.Linear(TOKEN_FEATURES, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        ).to(device)

        self.metrics = EpisodeMetrics(position)

        self.value = nn.Sequential(nn.Linear(TOKEN_FEATURES, 64), nn.Tanh(), nn.Linear(64, 1)).to(device)
        self.logStd = nn.Parameter(position.new_full((2,), -0.693147))
        self.networks = (self.cameraEncoder, self.model, self.valueEncoder, self.value)
        self.policyParameters = [*self.cameraEncoder.parameters(), *self.model.parameters(), self.logStd]
        self.valueParameters = [*self.value.parameters(), *self.valueEncoder.parameters()]
        self.parameters = [*self.policyParameters, *self.valueParameters]
        self.optimizer = torch.optim.Adam(self.parameters, lr=LEARNING_RATE)

        self.rollout = []
        self.startArena(robot, hazards=hazards, scene=scene, obstacle_specs=obstacle_specs)

        # Save every ten PPO rollout updates when the launcher supplies a path.
        self.checkpointPath = None
        self.optimizerUpdates = 0
        self.lastLoss = None

    def loadCheckpoint(self, path, *, loadOptimizer=True):
        # Load through CPU so a CUDA checkpoint can also open in the CPU viewer.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        try:
            self.cameraEncoder.load_state_dict(checkpoint["camera"])
            self.valueEncoder.load_state_dict(checkpoint["value_camera"])
        except (RuntimeError, KeyError):
            raise ValueError(
                f"{path} is not a checkpoint of this transformer: it is an MLP checkpoint (use the mlp backend)"
                " or predates the 5 cm map and goal-direction input (train a new one)"
            ) from None
        self.model.load_state_dict(checkpoint["model"])
        self.value.load_state_dict(checkpoint["value"])
        with torch.no_grad():
            self.logStd.copy_(checkpoint["log_std"])
        self.clampLogStd()
        self.optimizerUpdates = checkpoint["updates"]
        self.lastLoss = checkpoint.get("last_loss")
        if loadOptimizer:
            self.optimizer.load_state_dict(checkpoint["optimizer"])

    def policyAndValue(self, observation):
        rgb, depth, localMap, navigation = observation
        image = camera_input(rgb, depth)
        localMap = localMap.float() / 255.0
        features = self.cameraEncoder(image, localMap, navigation)
        # logStd is kept in range after each optimizer step (clampLogStd), as in the MLP.
        policy = torch.distributions.Normal(self.model(features), self.logStd.exp())
        return policy, self.value(self.valueEncoder(image, localMap, navigation)).squeeze(-1)
