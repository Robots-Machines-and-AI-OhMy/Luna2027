# Rover simulation and training

Run these commands from `RoverSimulationAndTraining`. Install the project with
`uv sync`, then run `uv run Simulation/setup.py --headless` for training and
evaluation. On Windows x64, run `uv run Simulation/setup.py` to also install
the software OpenGL viewer.

## Train

```powershell
uv run trainRover.py --model mlp
uv run trainRover.py --model gru
```

`mlp` uses the local obstacle map from `main`. It projects depth into a 5 cm
grid and reads a rover-centered window alongside RGB, depth, and navigation
features. `gru` uses RGB, depth, the relative goal, and rover motion. Its
64-unit recurrent state carries across goals and clears on respawn.

Both models use the same simulator, PPO update code, and 50-point hazard
penalty. Each camera renders 672×376 RGB and depth, and new models use 168×94
pooled frames. Physics runs at 120 Hz and the policy makes 10 decisions per
simulated second. A successful rover continues toward a new goal. A boulder
or wall collision, a hole entry, or 30 seconds on one goal causes a respawn.
Training rebuilds the arena every 256 simulated seconds.

Put device, rover count, visualization, seed, training duration, and resume
settings in [`training.toml`](training.toml). `--device`, `--num-envs`, and
`--viz` override those settings for one run. CPU mode supports one rover.
Use CUDA for multiple worlds. `--viz none` runs headless and
`--viz newton_gl` opens the viewer during training.

```powershell
uv run trainRover.py --model gru --device cuda --num-envs 8 --viz none
uv run trainRover.py --model mlp --device cuda --num-envs 2 --viz newton_gl
```

On the tested Windows CUDA setup, Newton GL can exit when the viewer reopens
for a new arena. Training saves a checkpoint when it stops. Use `--viz none`
for uninterrupted training across arenas.

Checkpoints are saved as `checkpoints/mlp/mlp<number>.pt` or
`checkpoints/gru/gru<number>.pt`, using the PPO update count as the number.
Saving the same update replaces its checkpoint, and each training run starts
a new `training.csv` in the model's directory. Both models save every 3,600
simulated seconds by default and again on a clean stop or Ctrl+C. Multiple
rovers share the same simulated clock. To resume, set `resume` in
`training.toml` to the checkpoint path and select its model. A resumed run
starts a fresh arena and restores the saved weights, optimizer, simulated
clock, and update count. The loader also supports local-map MLP checkpoints
from `main` and GRU checkpoints from `simplification`.

## Evaluate

```powershell
uv run evaluateRover.py "checkpoints/mlp/mlp300.pt"
```

Use the corresponding `checkpoints/mlp/` or `checkpoints/gru/` path. The evaluator
selects the model from the checkpoint. It runs one rover on each of 50 fixed
seeds, 10000–10049, for 900 simulated seconds per seed. It uses deterministic
actions and the same goal, hazard, and respawn rules as training. The
evaluation CSV contains one row per completed seed and a pooled summary.
Pass `--device cuda` for GPU evaluation or `--output PATH` to name the report.

Training prints and appends counts and percentages to CSV at every PPO
update. Evaluation prints and saves the same metrics per seed. Percentages
use completed goal attempts as the denominator and cover goals reached,
boulders hit, holes entered, walls hit, and timeouts. One attempt can register
multiple hazards. Percentages are blank in CSV and shown as `n/a` in the
terminal when no attempts finish.

## Watch

```powershell
uv run viewRover.py "checkpoints/gru/gru300.pt"
uv run viewRover.py "checkpoints/mlp/mlp300.pt" --record drive.mp4
```

The viewer uses deterministic steering and follows successive goals in one
arena. The orange sphere marks the current goal. Recording saves a
2560×1440 MP4 and finishes when the viewer closes or on Ctrl+C.
