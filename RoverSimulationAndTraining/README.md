# Rover simulation and training

Run these commands from `RoverSimulationAndTraining`. Install the project with
`uv sync`, then run `uv run Simulation/SetupSimulation.py --headless` for training and
evaluation. On Windows x64, run `uv run Simulation/SetupSimulation.py` to also install
the software OpenGL viewer.

## Train

Choose a model with `--model`.

```powershell
uv run TrainRoverPolicy.py --model mlp
uv run TrainRoverPolicy.py --model gru
uv run TrainRoverPolicy.py --model transformer
```

- `mlp` uses RGB, depth, navigation features, and the local obstacle map from
  `main`. It projects depth into a 5 cm grid and pools the rover-centered map
  features to a 16×16 grid. [MLP.py](AIControllers/MLP.py)
- `gru` uses RGB, depth, the relative goal, and rover motion. Its MLP feeds
  a 256-unit GRU whose hidden state carries across goals and clears on
  respawn. [MLP_GRU.py](AIControllers/MLP_GRU.py)
- `transformer` uses the same observations as `mlp`. It attends over camera
  patches, map patches, and a navigation token. The actor and critic have
  separate two-layer encoders. [Transformer.py](AIControllers/Transformer.py)

The MLP and transformer share [LocalMap.py](AIControllers/LocalMap.py).

All three models produce forward and turn commands and a value estimate.

Each model has about 2 million trainable parameters, including the actor and
critic. The MLP has 2,002,125, the GRU has 1,996,357, and the transformer has
1,997,093.

All models use the same simulator, reward function, and
[PPO update code](AIControllers/RoverLearning.py).
[`RoverController.py`](AIControllers/RoverController.py) selects the policy,
chooses actions, and computes rewards. [`RoverSimulation.py`](Simulation/RoverSimulation.py)
starts the simulator and runs each arena.
A wall hit, boulder hit, or hole entry costs 10 points plus credited progress.
Each camera renders 672×376 RGB and depth, and new models use 168×94 pooled
frames. Physics runs at 120 Hz and
the policy makes 10 decisions per simulated second. A successful rover
continues toward a new goal. A boulder or wall collision, a hole entry, or
30 seconds on one goal causes a respawn.
Training rebuilds the arena every 256 simulated seconds.

Put device, rover count, visualization, seed, training duration, and resume
settings in [`TrainingSettings.toml`](TrainingSettings.toml). `--device`, `--num-envs`, and
`--viz` override those settings for one run. CPU mode supports one rover.
Use CUDA for multiple worlds. `--viz none` runs headless and
`--viz newton_gl` opens the viewer during training.

```powershell
uv run TrainRoverPolicy.py --model gru --device cuda --num-envs 8 --viz none
uv run TrainRoverPolicy.py --model mlp --device cuda --num-envs 2 --viz newton_gl
```

On the tested Windows CUDA setup, Newton GL can exit when the viewer reopens
for a new arena. Training saves a checkpoint when it stops. Use `--viz none`
for uninterrupted training across arenas.

Checkpoints are saved as `checkpoints/<model>/<model><number>.pt`, using the
PPO update count as the number.
Saving the same update replaces its checkpoint, and each training run starts
a new `training.csv` in the model's directory. Each model saves every 10 PPO
updates by default (`checkpoint_updates`) and again on a clean stop or
Ctrl+C. To resume, set `resume` in
`TrainingSettings.toml` to the checkpoint path and select its model. A resumed run
starts a fresh arena and restores the saved weights, optimizer, simulated
clock, and update count. Use a checkpoint that matches the selected model and
architecture.

## Evaluate and report

```powershell
uv run RoverTools.py evaluate "checkpoints/mlp/mlp300.pt"
uv run RoverTools.py plot
uv run RoverTools.py compare
```

Use the corresponding `checkpoints/<model>/` path. The evaluator
selects the model from the checkpoint. It runs one rover on each of 50 fixed
seeds, 10000–10049, for 900 simulated seconds per seed. It uses deterministic
actions and the same goal, hazard, and respawn rules as training. The
evaluation CSV contains one row per completed seed and a pooled summary.
By default, it is saved to `evaluations/<model>.csv`. Use `--output PATH`
to save another report for the same model. Pass `--device cuda` for GPU evaluation.

Training prints and appends counts and percentages to CSV at every PPO
update. Evaluation prints and saves the same metrics per seed. Percentages
use completed goal attempts as the denominator and cover goals reached,
boulders hit, holes entered, walls hit, and timeouts. One attempt can register
multiple hazards. Percentages are blank in CSV and shown as `n/a` in the
terminal when no attempts finish.

`plot` reads each model's `training.csv` in the configured output directory
and plots outcomes through update 100.
`compare` uses the seed and duration pairs shared by every evaluation report.

## Watch

```powershell
uv run RoverTools.py watch "checkpoints/gru/gru300.pt"
uv run RoverTools.py watch "checkpoints/mlp/mlp300.pt" --record drive.mp4
```

The viewer uses deterministic steering and follows successive goals in one
arena. The orange sphere marks the current goal. Recording saves a
2560×1440 MP4 and finishes when the viewer closes or on Ctrl+C.
