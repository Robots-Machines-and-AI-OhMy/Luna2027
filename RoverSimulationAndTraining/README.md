# Rover simulation and training

Run these commands to set up the package:
## Setup

```powershell
uv sync
uv run Simulation/SetupSimulation.py --headless
```

On Windows x64, run `uv run Simulation/SetupSimulation.py` to install the software OpenGL viewer that is needed for IsaacLab viewing.

## Training the models

```powershell
uv run TrainRoverPolicy.py --model gru
```

Use `mlp`, `gru`, or `transformer`. Training defaults to running on a CUDA (Nvidia) GPU and runs until you stop it with Ctrl+C. Use `--device cpu --num-envs 1` for CPU training or `--max-simulated-seconds` to set a time limit.

The trainer saves checkpoints and `training.csv` under `checkpoints/<model>/`. Pass `--resume PATH` to continue from a checkpoint for the model you selected.

## Evaluate or record

```powershell
uv run RoverTools.py evaluate <path-to-checkpoint> --output <path-to-save.csv>
uv run RoverTools.py watch <path-to-checkpoint> --record <where-to-record.mp4>
```

Use the path to your own checkpoint in both commands. Evaluation writes one row per seed and a total row. Without `--output`, it writes to `evaluations/<model>.csv`. Pick a new filename for each report. Leave off `--record` to watch without saving a video.

Add `--help` to any command to see its options.
