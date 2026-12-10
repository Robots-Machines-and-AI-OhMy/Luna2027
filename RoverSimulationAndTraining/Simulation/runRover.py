from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from ._arena_assets import build_arena_assets
from ._support.runtime import configure_runtime


PHYSICS_HZ = 120
DT = 1 / PHYSICS_HZ
ACTION_STEPS = 12
ACTION_SECONDS = ACTION_STEPS * DT
ARENA_SECONDS = 256
ARENA_STEPS = ARENA_SECONDS * PHYSICS_HZ
WHEEL_RADIUS = 0.14796


@contextmanager
def open_simulation(device, arena, rocks, num_envs, viz, overview=False, recorder=None):
    cpu = device == "cpu"

    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.utils import instantiate
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
    from .scene import create_rover_scene

    solver = MJWarpSolverCfg(use_mujoco_cpu=cpu, integrator="implicitfast")
    if cpu:
        from ._support.physics import CpuMJWarpSolver

        solver.class_type = CpuMJWarpSolver
    sim_cfg = SimulationCfg(
        dt=DT, device=device, use_fabric=False,
        physics=NewtonCfg(use_cuda_graph=not cpu, solver_cfg=solver),
    )
    with ExitStack() as windows:
        scene_cfg = create_rover_scene(arena, rocks, num_envs)
        if viz == "newton_gl":
            from isaaclab.visualizers import PerspectiveCameraCfg, SceneCameraCfg, VisualizerCfg, WindowCfg
            from isaaclab_visualizers.newton import NewtonGLBackendCfg
            from ._support.opengl import close_windows, prepare_software_opengl

            if cpu:
                prepare_software_opengl()
            eye = (0, -6, 9) if overview else (1.8, -2.4, 1.5)
            size = (1100, 720)
            if recorder is not None:
                from ._support.recording import VIDEO_SIZE

                size = VIDEO_SIZE
            sim_cfg.visualizer_cfgs = [VisualizerCfg(
                backend=NewtonGLBackendCfg(enable_shadows=False, enable_picking=False),
                window=WindowCfg(size=size, fps=30),
                cameras=[
                    PerspectiveCameraCfg(eye=eye, lookat=(0, 0, 0.1)),
                    SceneCameraCfg(prim_path=scene_cfg.camera.prim_path),
                ],
            )]
        config = SimpleNamespace(sim=sim_cfg, scene=scene_cfg)
        windows.enter_context(launch_simulation(config, {"device": device, "visualizer": viz}))
        if viz == "newton_gl":
            windows.callback(close_windows)
        sim = SimulationContext(sim_cfg)
        scene = instantiate(scene_cfg)
        sim.reset()
        if recorder is not None:
            sim.add_render_callback("recording", lambda _: recorder.capture(sim))
            windows.callback(sim.remove_render_callback, "recording")
        print(f"Simulator ready on {device} with {num_envs} rover(s) sharing one arena layout", flush=True)
        yield sim, scene


def drive(sim, scene, controller, *, max_steps=None, after_action=None, realtime=False, show_goals=None):
    robot = scene["robot"]
    camera = scene["camera"]
    left = [robot.joint_names.index(f"wheel_{end}_left_joint") for end in ("front", "rear")]
    right = [robot.joint_names.index(f"wheel_{end}_right_joint") for end in ("front", "rear")]
    targets = robot.data.root_pos_w.torch.new_zeros((robot.num_instances, robot.num_joints))
    started = time.monotonic()
    steps = 0
    while sim.is_running() and (max_steps is None or steps < max_steps):
        forward, turn = controller.choose_action(camera)
        targets[:, left] = ((forward - turn).clamp(-1, 1) / WHEEL_RADIUS)[:, None]
        targets[:, right] = ((forward + turn).clamp(-1, 1) / WHEEL_RADIUS)[:, None]
        for _ in range(ACTION_STEPS):
            if not sim.is_running():
                return steps
            robot.actuators.target_command.set_velocity_index(value=targets)
            scene.write_data_to_sim()
            sim.step()
            scene.update(DT)
            controller.check_hazards()
            steps += 1
            if realtime:
                time.sleep(max(0, started + steps * DT - time.monotonic()))
        goals_changed = controller.finish_action()
        if goals_changed and show_goals is not None:
            show_goals()
        if after_action is not None:
            after_action(steps)
    return steps


@contextmanager
def open_arena(device, seed, *, num_envs=1, scoring=True, viz="none", recorder=None):
    with TemporaryDirectory(prefix="luna-arena-") as folder:
        arena = Path(folder)
        craters, rocks = build_arena_assets(arena, seed)
        with open_simulation(device, arena, rocks, num_envs, viz, overview=True, recorder=recorder) as (sim, scene):
            hazards = None
            if scoring:
                from ._support.hazards import RoverHazards

                hazards = RoverHazards(sim, craters)
            yield sim, scene, (*craters, *rocks), hazards


def refresh_camera(sim, scene):
    sim.forward()
    scene["camera"].update(ACTION_SECONDS, force_recompute=True)


def run_training(device, backend, *, num_envs, seed, max_steps, checkpoint_steps, checkpoint, folder, report, viz="none"):
    import torch
    from AIControllers.checkpoints import save_checkpoint
    from AIControllers.MLPController import ROLLOUT_ACTIONS, RoverController

    previous = checkpoint or {}
    physics_steps = previous.get("physics_steps", 0)
    stop_at = physics_steps + max_steps if max_steps else None
    arena = previous.get("arena", 0)
    controller = None
    saved = None
    torch.manual_seed(seed)

    def save():
        nonlocal saved
        progress = (controller.updates, physics_steps)
        if saved != progress:
            path = save_checkpoint(folder, controller.checkpoint(physics_steps, arena))
            saved = progress
            print(f"Saved {path}", flush=True)

    try:
        while stop_at is None or physics_steps < stop_at:
            arena_start = physics_steps
            arena_limit = ARENA_STEPS if stop_at is None else min(ARENA_STEPS, stop_at - arena_start)
            # Default evaluation seeds are in the lower half of the 32-bit seed space.
            layout_seed = 2**31 + (seed + arena) % 2**31
            arena += 1
            with open_arena(device, layout_seed, num_envs=num_envs, viz=viz) as (sim, scene, obstacles, hazards):
                if controller is None:
                    controller = RoverController(scene, backend, training=True, checkpoint=checkpoint)
                    checkpoint = None
                controller.attach(scene, obstacles, hazards, layout_seed)
                refresh_camera(sim, scene)
                camera = scene["camera"]

                def optimize():
                    summary = controller.finish_rollout(camera)
                    if summary is not None:
                        report(controller.updates, arena, physics_steps, summary)

                def after_action(steps):
                    nonlocal physics_steps
                    physics_steps = arena_start + steps
                    checkpoint_due = physics_steps % checkpoint_steps == 0
                    if len(controller.rollout) >= ROLLOUT_ACTIONS or checkpoint_due or steps == arena_limit:
                        optimize()
                    if checkpoint_due:
                        save()

                interrupted = True
                with suppress(KeyboardInterrupt):
                    steps = drive(
                        sim, scene, controller, max_steps=arena_limit, after_action=after_action,
                        realtime=viz == "newton_gl",
                    )
                    interrupted = False
                optimize()
                if interrupted or steps < arena_limit or not sim.is_running():
                    break
    except KeyboardInterrupt:
        pass
    if controller is not None:
        save()


def evaluate_case(device, backend, checkpoint, seed, steps):
    from AIControllers.MLPController import RoverController

    with open_arena(device, seed) as (sim, scene, obstacles, hazards):
        controller = RoverController(scene, backend, training=False, checkpoint=checkpoint)
        controller.attach(scene, obstacles, hazards, seed)
        refresh_camera(sim, scene)
        actual_steps = drive(sim, scene, controller, max_steps=steps)
        if actual_steps != steps:
            raise RuntimeError(f"Simulation stopped after {actual_steps} of {steps} steps for seed {seed}.")
        return controller.metrics.read()


def view(device, path, recorder=None):
    import random

    device = configure_runtime(device)
    import torch
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
    from isaaclab.sim import PreviewSurfaceCfg, SphereCfg

    from AIControllers.checkpoints import checkpoint_model, load_checkpoint
    from AIControllers.MLPController import RoverController

    checkpoint = load_checkpoint(path)
    with open_arena(device, random.randrange(2**32), scoring=False, viz="newton_gl", recorder=recorder) as arena:
        sim, scene, obstacles, hazards = arena
        controller = RoverController(scene, checkpoint_model(checkpoint), training=False, checkpoint=checkpoint)
        controller.attach(scene, obstacles, hazards)
        goal_marker = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/RoverGoal",
            markers={"goal": SphereCfg(
                radius=0.15, visual_material=PreviewSurfaceCfg(diffuse_color=(1.0, 0.25, 0.02)),
            )},
        ))
        height = controller.goals.new_full((1, 1), 0.35)

        def show_goals():
            goal_marker.visualize(translations=torch.cat((controller.goals, height), dim=1))

        show_goals()
        refresh_camera(sim, scene)
        with suppress(KeyboardInterrupt):
            drive(sim, scene, controller, realtime=True, show_goals=show_goals)
