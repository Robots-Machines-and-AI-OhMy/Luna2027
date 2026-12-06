"""Launch the rover simulator and hand it to a training backend."""

import argparse
from importlib import import_module
import os
from pathlib import Path
import random

from Simulation.runRover import add_simulation_arguments, open_simulation, run_simulator, validate_simulation_arguments


CONTROLLER_MODULES = {
    "random": "AIControllers.RandomController",
    "mlp": "AIControllers.MLPController",
    "transformer": "AIControllers.TransformerController",
}
# Controllers trained with PPO; they share the run loop, checkpoints, and evaluation.
TRAINABLE_BACKENDS = ("mlp", "transformer")
DEFAULT_ARENA_RESET_STEPS = 30_720


def run_mlp(args):
    controller = None
    remaining = args.steps or 0
    reset_steps = args.arena_reset_steps if args.arena_reset_steps is not None else DEFAULT_ARENA_RESET_STEPS
    if args.eval:
        reset_steps = 0
    layout_seed = args.seed
    seed_text = os.environ.get("ROVER_SEED")
    layout_rng = random.Random(int(seed_text) if seed_text else None)

    try:
        while True:
            chunk = min(remaining, reset_steps) if remaining and reset_steps else remaining or reset_steps
            with open_simulation(args.device, args.num_envs, args.viz, layout_seed=layout_seed) as (sim, scene):
                import torch
                RoverController = import_module(CONTROLLER_MODULES[args.backend]).RoverController
                from Simulation._support.hazards import RoverHazards

                hazards = RoverHazards(sim, scene.rover_craters)
                if controller is None:
                    if args.seed is not None:
                        torch.manual_seed(args.seed)
                    controller = RoverController(scene["robot"], scene=scene, hazards=hazards)
                    if args.load:
                        controller.loadCheckpoint(args.load, loadOptimizer=not args.eval)
                    if args.eval:
                        for module in (controller.cameraEncoder, controller.valueEncoder, controller.model, controller.value):
                            module.eval()
                    controller.checkpointPath = args.save
                else:
                    controller.startArena(scene["robot"], scene=scene, hazards=hazards)

                try:
                    steps = run_simulator(sim, scene, chunk, realtime=args.viz == "newton_gl", controller=controller)
                finally:
                    controller.finish()
                if not reset_steps or steps < chunk or not sim.is_running():
                    break
                if remaining:
                    remaining -= steps
                    if remaining == 0:
                        break

            layout_seed = layout_rng.randrange(2**31)
            print(f"Training arena reset after {steps:,} physics steps.", flush=True)
    except KeyboardInterrupt:
        pass

    if args.save and controller is not None:
        controller.saveCheckpoint(args.save)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_simulation_arguments(parser, default_viz="none")
    parser.add_argument(
        "--backend",
        required=True,
        metavar="BACKEND",
        help="random, mlp, transformer, or MODULE[:FUNCTION] for a custom training backend.",
    )
    parser.add_argument("--steps", type=int, help="Stop a controller run after N steps. 0 runs until Ctrl+C.")
    # Checkpoint flags apply to the trainable controllers (mlp and transformer).
    parser.add_argument(
        "--save", metavar="PATH",
        help="Base path for MLP checkpoints saved every 10 PPO rollouts and on exit.",
    )
    parser.add_argument("--load", type=Path, metavar="PATH", help="Resume MLP training from a checkpoint.")
    parser.add_argument("--eval", action="store_true", help="Evaluate a loaded MLP checkpoint with deterministic actions.")
    parser.add_argument("--seed", type=int, help="Seed the arena layout and MLP sampling.")
    parser.add_argument(
        "--arena-reset-steps", type=int,
        help=f"Generate a new MLP training arena every N physics steps (default: {DEFAULT_ARENA_RESET_STEPS:,}). 0 disables it.",
    )
    args = parser.parse_args()
    if (args.save or args.load) and args.backend not in TRAINABLE_BACKENDS:
        parser.error("--save and --load require --backend mlp or transformer")
    if args.load is not None and not args.load.is_file():
        parser.error(f"checkpoint not found: {args.load.resolve()}")
    if args.eval and (not args.load or args.save):
        parser.error("--eval requires --load and cannot be combined with --save")
    if args.arena_reset_steps is not None:
        if args.backend not in TRAINABLE_BACKENDS or args.eval:
            parser.error("--arena-reset-steps applies to mlp or transformer training")
        if args.arena_reset_steps < 0:
            parser.error("--arena-reset-steps must be non-negative")
    if args.seed is not None:
        if args.seed < 0 or args.seed >= 2**32:
            parser.error("--seed must be between 0 and 4294967295")
        os.environ["ROVER_SEED"] = str(args.seed)
    validate_simulation_arguments(parser, args)
    controller_run = args.backend in CONTROLLER_MODULES
    if args.steps is not None:
        if args.steps < 0:
            parser.error("--steps must be non-negative")
        if not controller_run:
            parser.error("--steps applies to the random, mlp, and transformer controllers")

    if args.backend in TRAINABLE_BACKENDS:
        run_mlp(args)
        return

    module_name, separator, function_name = CONTROLLER_MODULES.get(args.backend, args.backend).partition(":")
    if not separator:
        function_name = "RoverController" if controller_run else "train"
    if not all(part.isidentifier() for part in module_name.split(".")) or not function_name.isidentifier():
        parser.error("--backend must be an importable module name or MODULE:FUNCTION")

    with open_simulation(args.device, args.num_envs, args.viz) as (sim, scene):
        try:
            backend = import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name and (module_name == error.name or module_name.startswith(error.name + ".")):
                parser.error(f"Training backend module {module_name!r} was not found")
            raise
        entry = getattr(backend, function_name, None)
        if not callable(entry):
            parser.error(f"{module_name!r} must provide a callable {function_name}")
        if controller_run:
            controller = entry(robot=scene["robot"])
            run_simulator(sim, scene, args.steps or 0, realtime=args.viz == "newton_gl", controller=controller)
        else:
            entry(sim, scene)


if __name__ == "__main__":
    main()
