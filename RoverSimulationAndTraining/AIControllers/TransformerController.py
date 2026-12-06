import torch
import torch.nn as nn
from .episodes import EpisodeMetrics
from .MLPController import RoverController as MLPRoverController
from Simulation.scene import ZED_HEIGHT, ZED_WIDTH

TOKEN_FEATURES = 128     # width of every token
ATTENTION_HEADS = 8
TRANSFORMER_LAYERS = 8


def _strided(size, layers=3):
    # Output size of the stem's stride-2, padding-1, kernel-3 convolutions.
    for _ in range(layers):
        size = (size + 1) // 2
    return size


# The ZED's 168x94 image becomes a 21x12 grid of patch tokens, each covering 8x8 pixels.
PATCH_ROWS, PATCH_COLUMNS = _strided(ZED_HEIGHT), _strided(ZED_WIDTH)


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
        # 2 current position, 2 goal position in the body frame
        self.navigation = nn.Linear(2 + 2, TOKEN_FEATURES)
        # Learned position of each token: the navigation token, then the patches row by row
        self.position = nn.Parameter(torch.zeros(1, 1 + PATCH_ROWS * PATCH_COLUMNS, TOKEN_FEATURES))
        nn.init.trunc_normal_(self.position, std=0.02)
        # Pre-norm layers train more stably at PPO's learning rate. No dropout: the rollout's
        # sampled actions must come from the same network the update evaluates.
        layer = nn.TransformerEncoderLayer(
            TOKEN_FEATURES, ATTENTION_HEADS, dim_feedforward=2 * TOKEN_FEATURES, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, TRANSFORMER_LAYERS, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(TOKEN_FEATURES)

    def forward(self, image, navigation):
        patches = self.stem(image).flatten(2).transpose(1, 2)
        tokens = torch.cat((self.navigation(navigation).unsqueeze(1), patches), dim=1) + self.position
        return self.norm(self.transformer(tokens)[:, 0])


class RoverController(MLPRoverController):
    def __init__(self, robot, *, hazards=None, scene=None, obstacle_specs=(), **kwargs):
        position = robot.data.root_pos_w.torch[:, :2]
        device = position.device

        # Named cameraEncoder, model, and value like the MLP's so the launchers and the shared
        # update code treat both alike. Here the encoder also takes the navigation input.
        self.cameraEncoder = ObservationTransformer().to(device)

        # Outputs 2 numbers corresponding to target velocity and turn rate
        self.model = nn.Sequential(
            nn.Linear(TOKEN_FEATURES, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        ).to(device)

        self.metrics = EpisodeMetrics(position)

        self.value = nn.Sequential(nn.Linear(TOKEN_FEATURES, 64), nn.Tanh(), nn.Linear(64, 1)).to(device)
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

    def loadCheckpoint(self, path, *, loadOptimizer=True):
        # Load through CPU so a CUDA checkpoint can also open in the CPU viewer.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        try:
            self.cameraEncoder.load_state_dict(checkpoint["camera"])
        except RuntimeError:
            raise ValueError(f"{path} is not a transformer checkpoint (an MLP one? load it with the mlp backend)") from None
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
        image, navigation = observation
        features = self.cameraEncoder(self.normalizeImage(image), navigation)
        # logStd is kept in range after each optimizer step (clampLogStd), as in the MLP.
        policy = torch.distributions.Normal(self.model(features), self.logStd.exp())
        return policy, self.value(features).squeeze(-1)
