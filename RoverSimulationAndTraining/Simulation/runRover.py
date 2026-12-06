"""Run the rover through Isaac Lab's Newton backend on CPU or CUDA."""

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

if __name__ == "__main__" and not __package__:
    # Keep direct script launches working alongside `python -m Simulation.runRover`.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "Simulation"

from ._support.runtime import configure_runtime, verify_cpu_runtime
from .manualController import RoverController


DT = 1.0 / 120.0


def differential_drive(v, yaw_rate):
    # Wheel collision radius and left/right axle spacing from lunabot_2627.urdf.
    radius = 0.14796
    track_width = 0.541191
    return (v - yaw_rate * track_width / 2) / radius, (v + yaw_rate * track_width / 2) / radius


def run_simulator(sim, scene, max_steps, realtime=False, *, controller=None):
    import torch

    if controller is None:
        controller = RoverController()
    robot = scene["robot"]
    left_ids = [robot.joint_names.index(name) for name in ("wheel_front_left_joint", "wheel_rear_left_joint")]
    right_ids = [robot.joint_names.index(name) for name in ("wheel_front_right_joint", "wheel_rear_right_joint")]
    targets = robot.data.root_pos_w.torch.new_zeros((robot.num_instances, robot.num_joints))
    dt = sim.get_physics_dt()
    step = 0
    wall_start = time.monotonic()
    while sim.is_running() and (max_steps == 0 or step < max_steps):
        v, yaw_rate = controller.update(robot, scene["camera"], dt)
        left_speed, right_speed = differential_drive(v, yaw_rate)
        targets[:, left_ids] = torch.as_tensor(
            left_speed, device=targets.device, dtype=targets.dtype
        ).reshape(-1, 1)
        targets[:, right_ids] = torch.as_tensor(
            right_speed, device=targets.device, dtype=targets.dtype
        ).reshape(-1, 1)
        robot.actuators.target_command.set_velocity_index(value=targets)
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt)
        step += 1
        if realtime:
            # Pace visualizers near real time instead of racing past the scene.
            delay = wall_start + step * dt - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        # if step % 120 == 0:
        #     print(f"time={step * dt:.1f}s position={robot.data.root_pos_w.torch.tolist()}", flush=True)
    return step


def add_simulation_arguments(parser, default_viz=None):
    parser.add_argument("--num-envs", type=int, default=1, help="Number of independent rover worlds.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    viz_help = "Defaults to newton_gl for CPU and none for CUDA." if default_viz is None else "Defaults to headless."
    parser.add_argument("--viz", choices=["none", "newton_gl"], default=default_viz, help=viz_help)


def validate_simulation_arguments(parser, args):
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.device == "cpu" and args.num_envs > 1:
        parser.error("Native MuJoCo on CPU supports one world per process. Use --device cuda for --num-envs > 1.")


@contextmanager
def open_simulation(device, num_envs, viz=None, *, layout_seed=None, training_layouts=False):
    with TemporaryDirectory(prefix="luna-arena-") as asset_dir:
        yield from _open_simulation(device, num_envs, viz, layout_seed, Path(asset_dir), training_layouts)


def _open_simulation(device, num_envs, viz, layout_seed, asset_dir, training_layouts):
    device = configure_runtime(device)
    cpu = device == "cpu"
    viz = viz or ("newton_gl" if cpu else "none")

    import isaaclab.sim as sim_utils
    from isaaclab.app import launch_simulation
    from isaaclab.utils import instantiate
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    from .buildRover.makeRover import ROVER_USD, build_rover
    from .scene import create_rover_scene, create_training_scene

    if not ROVER_USD.is_file():
        build_rover()

    # Integrate velocity-servo damping implicitly on either solver.
    solver_cfg = MJWarpSolverCfg(use_mujoco_cpu=cpu, integrator="implicitfast")
    if cpu:
        from ._support.physics import CpuMJWarpSolver

        solver_cfg.class_type = CpuMJWarpSolver
    sim_cfg = sim_utils.SimulationCfg(
        dt=DT,
        device=device,
        use_fabric=False,
        physics=NewtonCfg(use_cuda_graph=not cpu, solver_cfg=solver_cfg),
    )
    if training_layouts:
        scene_cfg, craters, layouts = create_training_scene(num_envs, asset_dir, layout_seed)
        obstacles = layouts[0][1]
    else:
        scene_cfg, craters, boulders = create_rover_scene(num_envs, asset_dir, layout_seed)
        obstacles = (*craters, *boulders)
        layouts = None
    if viz == "newton_gl":
        from ._support.opengl import close_windows
        from isaaclab.visualizers import PerspectiveCameraCfg, SceneCameraCfg, VisualizerCfg, WindowCfg
        from isaaclab_visualizers.newton import NewtonGLBackendCfg

        if cpu:
            from ._support.opengl import prepare_software_opengl, verify_software_opengl

            prepare_software_opengl()
        sim_cfg.visualizer_cfgs = [VisualizerCfg(
            backend=NewtonGLBackendCfg(enable_shadows=False, enable_picking=False),
            window=WindowCfg(size=(1100, 720), fps=30),
            cameras=[
                PerspectiveCameraCfg(eye=(1.8, -2.4, 1.5), lookat=(0.0, 0.0, 0.1)),
                SceneCameraCfg(prim_path=scene_cfg.camera.prim_path),
            ],
        )]
    # Include the scene in launch validation so the camera resolves to Newton, never Kit.
    with launch_simulation(
        SimpleNamespace(sim=sim_cfg, scene=scene_cfg),
        {"visualizer": viz, "device": device},
    ), ExitStack() as cleanup:
        if viz == "newton_gl":
            cleanup.callback(close_windows)
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = instantiate(scene_cfg)
        scene.rover_obstacles = obstacles
        scene.rover_craters = craters
        scene.rover_layouts = layouts
        sim.reset()
        if cpu and viz == "newton_gl":
            verify_software_opengl()
        print(f"Isaac Lab rover initialized on {device}. Worlds: {scene.num_envs}", flush=True)
        yield sim, scene
        if cpu:
            verify_cpu_runtime()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_simulation_arguments(parser)
    parser.add_argument("--steps", type=int, default=0, help="Stop after N steps; 0 runs until Ctrl+C.")
    args = parser.parse_args()
    validate_simulation_arguments(parser, args)
    if args.steps < 0:
        parser.error("--steps must be non-negative")

    with open_simulation(args.device, args.num_envs, args.viz) as (sim, scene):
        realtime = args.viz == "newton_gl" or (args.viz is None and args.device == "cpu")
        run_simulator(sim, scene, args.steps, realtime=realtime)


if __name__ == "__main__":
    main()
