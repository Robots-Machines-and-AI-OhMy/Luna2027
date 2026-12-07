# Rover simulation and training

`Simulation` contains the simulator and `AIControllers` contains the controller
code for training. Both use this uv project and its Python 3.12 environment.
Run the commands below from `RoverSimulationAndTraining`.

The rover uses Isaac Lab and Newton for simulation. CPU mode uses native MuJoCo
and can run on a machine without a GPU. CUDA mode uses MuJoCo Warp. Both modes
share the same CUDA-enabled PyTorch install on Windows and Linux and run without
Isaac Sim. The commands below are for Windows x64 with
[Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/).

## Set up once

Install the Isaac Lab runtime files and software OpenGL for the CPU viewer.
Initial setup needs internet access. Add `--headless` if you only need headless runs.

```powershell
uv run Simulation/setup.py
```

## Run on CPU

```powershell
uv run Simulation/runRover.py --device cpu
```

CPU mode opens the Newton viewer by default. For a short headless check, add
`--viz none --steps 240`.

## Run on an NVIDIA GPU

Install a driver that supports CUDA 12.8 and check that `nvidia-smi` lists the
GPU.

```powershell
uv run Simulation/runRover.py --device cuda
```

CUDA mode defaults to headless and uses the first visible GPU. The command
prints the simulation device on startup. Use `--steps 0` or omit `--steps` to run
until Ctrl+C. Headless mode keeps the camera active.

## Run parallel rover worlds

With `--device cuda`, set `--num-envs` to the number of independent rover worlds
to simulate together.

```powershell
uv run Simulation/runRover.py --device cuda --num-envs 8 --steps 240
```

All rovers start at the same coordinates and share one static arena layout.
Each world has its own rover physics and camera. CPU mode supports one world per process.

## Use the visualizer

Middle-drag to orbit, Shift + middle-drag to pan, and scroll to zoom.
The camera selector switches to the rover's front camera. Close the window
or press Ctrl+C to stop. The first run may take longer while kernels compile.

## Launch a training backend

Select `random` for `AIControllers/RandomController.py` or `mlp` for
`AIControllers/MLPController.py`.

```powershell
uv run trainRover.py --backend random --device cpu --num-envs 1 --viz newton_gl
uv run trainRover.py --backend mlp --device cuda --num-envs 8 --viz none
```

CPU supports one rover world per process. Use CUDA for multiple worlds.
Choose `--viz newton_gl` for the viewer or `--viz none` for a headless run.

These commands call the selected controller's `update()` method each simulation
step. Add `--steps 240` for a bounded run. The `mlp` controller trains from
128-action PPO rollouts. It samples clear goals; a rover that reaches one is
given the next from where it stopped and keeps driving. It respawns after
hitting an obstacle, entering a crater, or spending 30 seconds on one goal, and a
hazard also takes back the progress reward earned toward the current goal. Each
goal reached or missed counts as one attempt in the training log, which reports
success rate, mean time for successful attempts,
collisions per attempt, and crater entries per attempt. Each line ends with the
PPO update's health: gradient steps taken out of those planned (an update stops
early once the policy has moved too far from the one that collected the
rollout; a new network often stops after a step or two for its first few
updates), mean approximate KL divergence, and the share of samples past the 0.2
clip range.

The policy and value function have separate camera encoders, so the value loss
does not shape the policy's view of obstacles. The position input is reported
in a map frame with a random origin and heading for every attempt, so the policy
cannot memorize where the current layout's hazards are; the goal is given
relative to the rover, as a direction and a distance so that the direction stays
clear up close. Timeouts are treated as interruptions, not endings.

Each rover also builds its own local map (`AIControllers/localmap.py`) from its
depth camera: every frame is projected into a 5 cm top-down grid of seen ground,
raised points (boulders), and sunken points (craters). Maps are never shared and
start empty at every spawn, so a rover knows only what its camera has shown it
since then. The policy receives a 6.4 m window of the map turned to the rover's
heading (4 m ahead, 2.4 m behind), so obstacles that have left the camera's view,
beside the body or under the front wheels, are still known.

The camera renders 336x188 RGB plus depth. The local map uses the full depth
image; the networks get both pooled to 168x94 to fit in GPU memory. Their depth is
encoded linearly from 0.3 m (1) to 5 m (1/255); no depth (too close, out of
range, or sky) reads 0. The MLP's camera
encoder is a strided CNN max-pooled to a 4x7 grid, so small obstacles keep their
signal and rough position in the view. The policy's two outputs, forward and
turn, are mixed into left and right wheel speeds of up to 1 m/s each way, so a
full turn spins the rover in place with one side forward and the other in
reverse (`MAX_WHEEL_SPEED` in `AIControllers/MLPController.py`).

MLP training also rebuilds the arena with a new rock and crater layout every
30,720 physics steps while retaining the policy and optimizer. Use
`--arena-reset-steps N` to change the interval or `--arena-reset-steps 0` to
keep one layout throughout training. `--seed` makes the sequence of layouts
repeatable, and `--eval` uses a single layout for checkpoint comparisons.

Train and evaluate a checkpoint with a fixed arena and sampling seed. Use the
same seed and step budget when comparing checkpoints.

```powershell
uv run trainRover.py --backend mlp --device cpu --viz none --seed 42 --steps 20000 --save rover.pt
uv run trainRover.py --backend mlp --device cpu --viz none --seed 123 --steps 20000 --eval --load "path\to\checkpoint.pt"
```

### Transformer controller

`--backend transformer` (`AIControllers/TransformerController.py`) is the model
to compare against the MLP. It shares the MLP's observations, rewards, attempt
resets, PPO updates, checkpoints, and metrics; only the network differs. A
strided conv stem cuts the RGB + depth image into a 21x12 grid of patch tokens,
the local map window becomes 16x16 map tokens, the position and goal form one
more token, and two transformer layers let that navigation token attend over
the image and the map. Every flag above works the same way.

```powershell
uv run trainRover.py --backend transformer --device cuda --num-envs 64 --viz none --seed 42 --save transformer\rover.pt
uv run trainRover.py --backend transformer --device cuda --viz none --seed 123 --steps 20000 --eval --load "path\to\transformer-checkpoint.pt"
uv run viewRover.py "path\to\transformer-checkpoint.pt" --model transformer
```

### Record a video

Add `--record` to `viewRover.py` to save what the viewer shows as a 1080p MP4.
The viewer's side panel is left out, and moving the camera moves the shot. The
recording ends when you close the window, press Ctrl+C, or reach `--steps` (120
per second of video). To repeat an arena, set `ROVER_SEED` to the layout seed
printed at startup; the goals will still differ.

```powershell
uv run viewRover.py "path\to\checkpoint.pt" --device cuda --record rover.mp4
```

Checkpoints from one controller do not load into the other, and checkpoints of
either saved before the 5 cm map and goal-direction input do not load.

To launch your own training code, pass its module name to `trainRover.py`.
For example, a module you add at `AIControllers/my_trainer.py` can expose a
`train(sim, scene)` function.

```powershell
uv run trainRover.py --backend AIControllers.my_trainer --device cuda --num-envs 8 --viz none
```

Use `MODULE:FUNCTION` to select a function with a different name. Training
defaults to headless. Pass `--viz newton_gl` to open the viewer. The entry point
provides the initialized simulator and scene, including `scene["robot"]`,
and `scene["camera"]`. The backend owns the training loop,
rewards, episode resets, and checkpointing.

## Edit the simulation

In `Simulation`, edit `manualController.py` for driving logic, `scene.py` for the
robot and sensors, and `runRover.py` for the simulation loop. The controller returns
forward speed (m/s) and yaw rate (rad/s). The camera models a ZED 2i: color is
`camera.data.output["rgb"].torch` and depth (m) is `camera.data.output["distance_to_image_plane"].torch`.

The simulation loads `assets/lunabot_2627/lunabot_2627.usda`, converted from
`buildRover/lunabot_2627.urdf` and the visual/collision meshes in `buildRover/meshes/`.
If the USD is missing, the runner builds it automatically. After editing the URDF
or meshes, rebuild it with the following command.

```powershell
uv run Simulation/buildRover/makeRover.py
```
