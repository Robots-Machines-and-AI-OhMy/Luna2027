# Rover simulation and training

Run these commands from this folder. Install the project environment with `uv sync`.
Run `uv run Simulation/setup.py --headless` to prepare the simulator runtime.
On Windows, run `uv run Simulation/setup.py` to also install the CPU viewer.

## Arenas

Training runs the rovers in independent worlds with one shared rock and crater
layout. A rover that reaches a goal continues from its current pose toward a
new goal. A boulder collision, wall collision, crater entry, or 30 simulated
seconds on one goal resets that rover. Hazards also take back the progress
reward earned toward the current goal. Every 256 simulated seconds (30,720
physics steps), training rebuilds the arena and carries forward the policy and
optimizer. The crater surface uses 1 cm visual cells and 6 cm collision cells.
Arena files are temporary.

## Training

```powershell
uv run trainRover.py --device cpu --save rover-gru.pt
uv run trainRover.py --device cuda --num-envs 8 --save rover-gru.pt
uv run trainRover.py --device cuda --num-envs 8 --load rover-gru.pt --save rover-gru.pt
uv run trainRover.py --device cuda --num-envs 8 --no-gru --save rover-mlp.pt
```

The camera renders 672×376 RGB and depth with a 100 m far clip. The depth input
models returns from 0.3 to 20 m, with linear contrast out to 8 m. New models
use a convolutional encoder on the 168×94 pooled RGB and depth frames and
also receive the goal relative to the rover. PPO makes up to four passes per
rollout and stops early if the updated policy moves too far from the one
that collected the rollout.
Press Ctrl+C to stop and save when `--save` is set. CPU mode supports one rover.

New GRU models normalize the actor's camera and navigation features before
the 64-unit GRU. The feed-forward critic has its own camera encoder and
feature layers. PPO clips the actor and critic gradients separately.
Each rover keeps its own hidden state across goals and clears it on respawn
or arena rebuild. PPO trains on sequences of up to 32 consecutive decisions
per rover. To resume, pass a checkpoint to `--load`. The trainer and viewer
select its saved architecture and input size. Start a new training run to
use the separate critic and GRU input normalization.

## Viewer

```powershell
uv run viewRover.py rover-gru.pt --device cpu
uv run viewRover.py rover-gru.pt --record drive.mp4
```

The overview shows the goal as an orange sphere, including in 2560×1440 MP4
recordings. Closing the viewer or pressing Ctrl+C finishes the recording.
Training runs headless. The viewer uses one layout, runs the checkpoint with
deterministic steering, and continues from each goal without respawning.
