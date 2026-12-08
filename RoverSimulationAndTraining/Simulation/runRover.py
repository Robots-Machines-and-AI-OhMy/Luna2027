from contextlib import ExitStack, contextmanager, suppress
from itertools import count
from pathlib import Path
import random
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


def drive(sim, scene, controller, realtime=False, show_goals=None):
    robot = scene["robot"]
    camera = scene["camera"]
    left = [robot.joint_names.index(f"wheel_{end}_left_joint") for end in ("front", "rear")]
    right = [robot.joint_names.index(f"wheel_{end}_right_joint") for end in ("front", "rear")]
    targets = robot.data.root_pos_w.torch.new_zeros((robot.num_instances, robot.num_joints))
    started = time.monotonic()
    steps = 0
    while sim.is_running():
        forward, turn = controller.choose_action(camera)
        targets[:, left] = ((forward - turn).clamp(-1, 1) / WHEEL_RADIUS)[:, None]
        targets[:, right] = ((forward + turn).clamp(-1, 1) / WHEEL_RADIUS)[:, None]
        for _ in range(ACTION_STEPS):
            if not sim.is_running():
                return False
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
        if controller.training and steps == ARENA_STEPS:
            return sim.is_running()
    return False


def run(device, num_envs, viz, load=None, save=None, training=True, recorder=None, *, gru=True):
    if training:
        viz = "none"
    device = configure_runtime(device)
    from AIControllers.MLPController import RoverController, load_checkpoint
    from ._support.hazards import RoverHazards

    checkpoint = load_checkpoint(load) if load else None
    seeds = count(random.randrange(2**32))
    controller = None
    try:
        while True:
            with TemporaryDirectory(prefix="luna-arena-") as folder, ExitStack() as stack:
                arena = Path(folder)
                craters, rocks = build_arena_assets(arena, next(seeds))
                sim, scene = stack.enter_context(open_simulation(
                    device, arena, rocks, num_envs, viz, overview=not training, recorder=recorder,
                ))
                obstacles = (*craters, *rocks)
                hazards = RoverHazards(sim, craters) if training else None
                if controller is None:
                    controller = RoverController(
                        scene, obstacles, hazards, training=training, save_path=save, checkpoint=checkpoint, gru=gru,
                    )
                else:
                    controller.attach(scene, obstacles, hazards)

                show_goals = None
                if not training and viz == "newton_gl":
                    import torch
                    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
                    from isaaclab.sim import PreviewSurfaceCfg, SphereCfg

                    goal_marker = VisualizationMarkers(VisualizationMarkersCfg(
                        prim_path="/Visuals/RoverGoal",
                        markers={"goal": SphereCfg(
                            radius=0.15,
                            visual_material=PreviewSurfaceCfg(diffuse_color=(1.0, 0.25, 0.02)),
                        )},
                    ))
                    height = controller.goals.new_full((num_envs, 1), 0.35)

                    def show_goals():
                        goal_marker.visualize(translations=torch.cat((controller.goals, height), dim=1))

                    show_goals()

                sim.forward()
                camera = scene["camera"]
                camera.update(ACTION_SECONDS, force_recompute=True)
                keep_running = False
                with suppress(KeyboardInterrupt):
                    keep_running = drive(sim, scene, controller, realtime=viz == "newton_gl", show_goals=show_goals)
                if training:
                    controller.finish_rollout(camera)
                if not keep_running:
                    break
            print(f"Regenerating arena after {ARENA_STEPS * DT:g} simulated seconds", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if save and controller is not None:
            controller.save(save)
