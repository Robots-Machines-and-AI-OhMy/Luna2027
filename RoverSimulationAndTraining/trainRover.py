"""Launch the rover simulator and hand it to a training backend."""

import argparse
from importlib import import_module

from Simulation.runRover import add_simulation_arguments, open_simulation, run_simulator, validate_simulation_arguments


CONTROLLER_MODULES = {
    "random": "AIControllers.RandomController",
    "mlp": "AIControllers.MLPController",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_simulation_arguments(parser, default_viz="none")
    parser.add_argument(
        "--backend",
        required=True,
        metavar="BACKEND",
        help="random, mlp, or MODULE[:FUNCTION] for a custom training backend.",
    )
    parser.add_argument("--steps", type=int, help="Stop a controller run after N steps. 0 runs until Ctrl+C.")
    # Checkpoint flags apply to the trainable MLP controller.
    parser.add_argument(
        "--save", metavar="PATH",
        help="Base path for new MLP checkpoints saved every 1,000 updates and on exit.",
    )
    parser.add_argument("--load", metavar="PATH", help="Resume MLP training from a checkpoint.")
    args = parser.parse_args()
    if (args.save or args.load) and args.backend != "mlp":
        parser.error("--save and --load require --backend mlp")
    validate_simulation_arguments(parser, args)
    controller_run = args.backend in CONTROLLER_MODULES
    if args.steps is not None:
        if args.steps < 0:
            parser.error("--steps must be non-negative")
        if not controller_run:
            parser.error("--steps applies to the random and mlp controllers")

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
            controller_options = {}
            if args.backend == "mlp":
                from Simulation._support.hazards import RoverHazards

                controller_options["hazards"] = RoverHazards(sim)
            controller = entry(robot=scene["robot"], **controller_options)
            # Restore the training state before starting a fresh simulation run.
            if args.load:
                controller.loadCheckpoint(args.load)
            if args.save:
                controller.checkpointPath = args.save

            try:
                run_simulator(sim, scene, args.steps or 0, realtime=args.viz == "newton_gl", controller=controller)
            except KeyboardInterrupt:
                if not args.save:
                    raise
            # Save the latest weights after a bounded run, viewer close, or Ctrl+C.
            if args.save:
                controller.saveCheckpoint(args.save)
        else:
            entry(sim, scene)


if __name__ == "__main__":
    main()
