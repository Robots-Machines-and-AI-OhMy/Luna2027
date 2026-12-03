# Rover simulation

The rover uses Isaac Lab and Newton for simulation. CPU mode uses native MuJoCo
and can run on a machine without a GPU. CUDA mode uses MuJoCo Warp and a
CUDA-enabled PyTorch build. Both modes run without Isaac Sim. The commands below
are for Windows x64 with
[Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/).

## Run on CPU

From the `Simulation` folder, set up the CPU environment and run a short
headless check.

```powershell
uv run --locked python setup.py --headless
uv run --locked python runRover.py --device cpu --viz none --steps 240
```

CPU is the default device and dependency group. Use `uv run --locked python setup.py`
without `--headless` to install software OpenGL for the CPU viewer.
Initial setup needs internet access.

## Run on an NVIDIA GPU

Install a driver that supports CUDA 12.8 and check that `nvidia-smi` lists the
GPU. The CUDA group installs the matching PyTorch wheels. In PowerShell, from
the `Simulation` folder, use a separate environment to keep both builds installed.

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv-cuda'
uv run --locked --no-group cpu --group cuda python setup.py --headless
uv run --locked --no-group cpu --group cuda python runRover.py --device cuda --viz none --steps 240
Remove-Item Env:UV_PROJECT_ENVIRONMENT
```

CUDA mode defaults to headless and uses the first visible GPU. The command
prints the simulation device on startup. Use `--steps 0` or omit `--steps` to run
until Ctrl+C. Headless mode keeps the camera and lidar active.

## Run parallel rover worlds

In the CUDA environment, set `--num-envs` to the number of independent rover
worlds to simulate together.

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv-cuda'
uv run --locked --no-group cpu --group cuda python runRover.py --device cuda --viz none --num-envs 8 --steps 240
Remove-Item Env:UV_PROJECT_ENVIRONMENT
```

All rovers start at the same coordinates and share one static arena layout.
Each world has its own rover physics and camera, and the lidar sees only the
shared obstacles. CPU mode supports one world per process.

## Run with the visualizer

```powershell
uv run --locked python runRover.py --viz newton_gl
```

After the CPU viewer setup, this opens the native Newton 3D window using CPU
software OpenGL. The visualizer is the default in CPU mode.

Middle-drag to orbit, Shift + middle-drag to pan, and scroll to zoom.
The camera selector switches to the rover's front camera. Close the window
or press Ctrl+C to stop. The first run may take longer while kernels compile.

## Connect a training loop

`runRover.py` uses a fixed controller by default. A controller can return
one speed tensor and one yaw-rate tensor, each of shape `(num_envs,)`, to
drive the rovers independently. Sensor tensors use the same leading
environment dimension. A training loop provides the policy, rewards, and
episode resets. Use `robot.data.root_pos_w.torch.device` for the policy and
observations, and reset only the environments whose episodes ended.

## Edit the simulation

Edit `manualController.py` for driving logic, `scene.py` for the robot and
sensors, and `runRover.py` for the simulation loop. The controller returns
forward speed (m/s) and yaw rate (rad/s). Camera and lidar tensors are available
through `camera.data.output["rgb"].torch` and `lidar.data.ray_hits_w.torch`.

The simulation loads `assets/lunabot_2627/lunabot_2627.usda`, converted from
`buildRover/lunabot_2627.urdf` and the visual/collision meshes in `buildRover/meshes/`.
If the USD is missing, the runner builds it automatically. After editing the URDF
or meshes, rebuild it from this folder with:

```powershell
uv run python buildRover/makeRover.py
```
