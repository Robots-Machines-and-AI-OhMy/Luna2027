"""Run the rover through Isaac Lab's Newton backend on CPU or CUDA."""

import argparse
from contextlib import ExitStack
import time
from types import SimpleNamespace

from _support.runtime import configure_runtime, verify_cpu_runtime
from manualController import RoverController

DT = 1.0 / 120.0


def differential_drive(v, yaw_rate):
    # Wheel collision radius and left/right axle spacing from lunabot_2627.urdf.
    radius = 0.14796
    track_width = 0.541191
    return (v - yaw_rate * track_width / 2) / radius, (v + yaw_rate * track_width / 2) / radius


def run_simulator(sim, scene, max_steps, realtime=False):
    import torch

    controller = RoverController()
    robot = scene["robot"]
    left_ids = [robot.joint_names.index(name) for name in ("wheel_front_left_joint", "wheel_rear_left_joint")]
    right_ids = [robot.joint_names.index(name) for name in ("wheel_front_right_joint", "wheel_rear_right_joint")]
    targets = robot.data.root_pos_w.torch.new_zeros((robot.num_instances, robot.num_joints))
    dt = sim.get_physics_dt()
    step = 0
    wall_start = time.monotonic()
    while sim.is_running() and (max_steps == 0 or step < max_steps):
        v, yaw_rate = controller.update(robot, scene["camera"], scene["lidar"], dt)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=0, help="Stop after N steps; 0 runs until Ctrl+C.")
    parser.add_argument("--num-envs", type=int, default=1, help="Independent rover worlds sharing one static arena.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--viz", choices=["none", "newton_gl"], help="Defaults to newton_gl for CPU and none for CUDA.")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be non-negative")
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.device == "cpu" and args.num_envs > 1:
        parser.error("Native MuJoCo on CPU supports one world per process. Use --device cuda for --num-envs > 1.")

    device = configure_runtime(args.device)
    cpu = device == "cpu"
    viz = args.viz or ("newton_gl" if cpu else "none")

    import isaaclab.sim as sim_utils
    from isaaclab.app import launch_simulation
    from isaaclab.utils import instantiate
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    from buildRover.makeRover import ROVER_USD, build_rover
    from scene import RoverSceneCfg

    if not ROVER_USD.is_file():
        build_rover()

    # Integrate velocity-servo damping implicitly on either solver.
    solver_cfg = MJWarpSolverCfg(use_mujoco_cpu=cpu, integrator="implicitfast")
    if cpu:
        from _support.physics import CpuMJWarpSolver

        solver_cfg.class_type = CpuMJWarpSolver
    sim_cfg = sim_utils.SimulationCfg(
        dt=DT,
        device=device,
        use_fabric=False,
        physics=NewtonCfg(use_cuda_graph=not cpu, solver_cfg=solver_cfg),
    )
    # Each rover has its own Newton world at the origin of the same global arena.
    scene_cfg = RoverSceneCfg(num_envs=args.num_envs, env_spacing=0.0)
    if viz == "newton_gl":
        from _support.opengl import close_windows
        from isaaclab.visualizers import PerspectiveCameraCfg, SceneCameraCfg, VisualizerCfg, WindowCfg
        from isaaclab_visualizers.newton import NewtonGLBackendCfg

        if cpu:
            from _support.opengl import prepare_software_opengl, verify_software_opengl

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
        sim.reset()
        if cpu and viz == "newton_gl":
            verify_software_opengl()
        print(f"Isaac Lab rover initialized on {device}. Worlds: {scene.num_envs}", flush=True)
        run_simulator(sim, scene, args.steps, realtime=viz != "none")
        if cpu:
            verify_cpu_runtime()


if __name__ == "__main__":
    main()
