# Rover simulation and training

Run these commands from this folder. Install the project environment with `uv sync`.
Run `uv run Simulation/setup.py --headless` to prepare the simulator runtime.
On Windows, run `uv run Simulation/setup.py` to also install the CPU viewer.

## Arenas

Training runs the rovers in independent worlds with one shared rock and crater
layout. A goal or hazard resets only that rover's pose and goal on the current
layout. Every 120 simulated seconds (14,400 physics steps), training rebuilds
the arena with a fresh layout and carries forward the policy and optimizer.
The checkpoint viewer uses one layout per session. Arena files are temporary.

## Training

```powershell
uv run trainRover.py --device cpu --model mlp --save rover.pt
uv run trainRover.py --device cuda --num-envs 8 --viz none --save rover.pt
uv run trainRover.py --device cpu --load rover.pt --save rover.pt
```

The MLP uses pooled RGB, depth, and the goal relative to the rover. PPO makes
one pass over each rollout. Press Ctrl+C to stop and save when `--save` is set.
The new MLP uses its own checkpoint format. CPU mode supports one rover.

## Viewer

```powershell
uv run viewRover.py rover.pt --device cpu
uv run viewRover.py rover.pt --record drive.mp4
```

The overview shows the goal as an orange sphere, including in recordings.
Closing the viewer or pressing Ctrl+C finishes the MP4 recording.
Training runs headless. The viewer runs the checkpoint with deterministic steering.
