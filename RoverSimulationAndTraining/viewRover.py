"""Watch a rover drive using a saved MLP or transformer checkpoint."""

import argparse
from contextlib import ExitStack, suppress
from pathlib import Path

from Simulation.runRover import open_simulation, run_simulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to a checkpoint saved by trainRover.py.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--model", choices=["mlp", "transformer"], default="mlp",
        help="Controller the checkpoint was trained with (trainRover.py --backend).",
    )
    parser.add_argument("--steps", type=int, default=0, help="Stop after N physics steps. 0 runs until closed.")
    parser.add_argument(
        "--record", type=Path, metavar="PATH",
        help="Save a 1080p MP4 of the viewer window until it closes or --steps is reached.",
    )
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    if args.steps < 0:
        parser.error("--steps must be non-negative")
    windowOptions = {}
    if args.record:
        if args.record.suffix.lower() != ".mp4":
            parser.error("--record path must end in .mp4")
        if args.record.exists():
            parser.error(f"recording already exists: {args.record}")
        from Simulation._support.recording import VIDEO_SIZE, VideoRecorder

        windowOptions["window_size"] = VIDEO_SIZE

    # Let the simulator configure CPU or CUDA before importing PyTorch and the controller.
    with open_simulation(args.device, num_envs=1, viz="newton_gl", **windowOptions) as (sim, scene):
        import torch
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
        from isaaclab.sim import PreviewSurfaceCfg, SphereCfg

        if args.model == "transformer":
            from AIControllers.TransformerController import RoverController
        else:
            from AIControllers.MLPController import RoverController

        # Newton GL draws this marker separately from the scene and its sensors.
        goalMarker = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/RoverGoal",
            markers={
                "goal": SphereCfg(
                    radius=0.15,
                    visual_material=PreviewSurfaceCfg(diffuse_color=(1.0, 0.25, 0.02)),
                ),
            },
        ))

        recorder = None

        class ViewingController(RoverController):
            def showGoal(self):
                height = self.goals.new_full((self.goals.shape[0], 1), 0.35)
                goalMarker.visualize(translations=torch.cat((self.goals, height), dim=-1))

            def update(self, robot, camera, dt):
                if recorder is not None:
                    recorder.update()
                # Goals can change when the policy chooses its next command.
                choosingCommand = self.stepsBeforeUpdate == 0
                command = super().update(robot, camera, dt)
                if choosingCommand:
                    self.showGoal()
                return command

        # Use the saved weights with deterministic actions and no optimizer updates.
        controller = ViewingController(robot=scene["robot"], obstacle_specs=scene.rover_obstacles)
        controller.loadCheckpoint(args.checkpoint, loadOptimizer=False)
        for module in controller.networks:
            module.eval()

        # Start the checkpoint viewer with an overview so distant goals are in frame.
        # Recordings start closer so the arena fills the shot.
        eye, target = ((0.0, -4.6, 4.2), (0.0, -0.4, 0.0)) if args.record else ((0.0, -5.5, 12.0), (0.0, 0.0, 0.0))
        sim.visualizers[0].set_camera_view(eye=eye, target=target)
        controller.showGoal()
        # Ctrl+C or closing the window still finishes the video file.
        with suppress(KeyboardInterrupt), ExitStack() as cleanup, torch.no_grad():
            if args.record:
                recorder = VideoRecorder(args.record, sim)
                cleanup.callback(recorder.close)
            run_simulator(sim, scene, args.steps, realtime=True, controller=controller)


if __name__ == "__main__":
    main()
