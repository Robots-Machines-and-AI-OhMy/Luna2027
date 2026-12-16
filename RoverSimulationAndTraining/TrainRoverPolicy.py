"""Train an MLP, GRU, or transformer with the settings in TrainingSettings.toml."""

import argparse
import csv
from pathlib import Path
import tomllib

from AIControllers.RoverLearning import MODELS
from Simulation.RoverSimulation import PHYSICS_HZ, configure_runtime, run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=MODELS, required=True,
        help="mlp and transformer use a local obstacle map. gru uses recurrent RGB/depth features.",
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), help="Override the simulation device in TrainingSettings.toml.",
    )
    parser.add_argument("--num-envs", type=int, help="Override the number of rover worlds in TrainingSettings.toml.")
    parser.add_argument(
        "--viz", choices=("none", "newton_gl"), help="Run headless or open the Newton GL viewer.",
    )
    args = parser.parse_args()

    config_path = Path(__file__).with_name("TrainingSettings.toml")
    try:
        with config_path.open("rb") as file:
            config = tomllib.load(file)
        device = args.device or config["device"]
        num_envs = args.num_envs if args.num_envs is not None else config["num_envs"]
        viz = args.viz or config["viz"]
        seed = config["seed"]
        checkpoint_updates = config["checkpoint_updates"]
        max_seconds = config["max_simulated_seconds"]
        output = config_path.parent / config["output_dir"]
        resume = config_path.parent / config["resume"] if config["resume"] else None
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(f"{config_path.name}: {error}")

    if device not in ("cpu", "cuda"):
        parser.error("TrainingSettings.toml: device must be cpu or cuda")
    if viz not in ("none", "newton_gl"):
        parser.error("TrainingSettings.toml: viz must be none or newton_gl")
    if type(num_envs) is not int or num_envs < 1:
        parser.error("The number of rover worlds must be a positive integer.")
    if device == "cpu" and num_envs != 1:
        parser.error('CPU mode supports one rover. Use --device cuda or set device = "cuda" in TrainingSettings.toml.')
    if type(seed) is not int or not 0 <= seed < 2**31:
        parser.error("TrainingSettings.toml: seed must be an integer from 0 through 2147483647")
    if type(checkpoint_updates) is not int or checkpoint_updates < 1:
        parser.error("TrainingSettings.toml: checkpoint_updates must be a positive integer")
    if type(max_seconds) is not int or max_seconds < 0:
        parser.error("TrainingSettings.toml: max_simulated_seconds must be a nonnegative integer")
    if resume is not None and not resume.is_file():
        parser.error(f"Checkpoint not found: {resume}")

    device = configure_runtime(device)
    from AIControllers.RoverLearning import EpisodeMetrics, load_checkpoint

    try:
        checkpoint = load_checkpoint(resume, args.model) if resume else None
    except ValueError as error:
        parser.error(str(error))

    folder = output / args.model
    folder.mkdir(parents=True, exist_ok=True)
    metrics = folder / "training.csv"
    print(f"Training {args.model}. Metrics and checkpoints: {folder}", flush=True)
    counts = dict.fromkeys(("attempts", *EpisodeMetrics.OUTCOMES), 0)
    with metrics.open("w", newline="", encoding="utf-8") as file:
        columns = ["update", "arena", "physics_steps", "simulated_seconds", *EpisodeMetrics.csv_row(counts)]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        file.flush()

        def report(update, arena, physics_steps, summary):
            seconds = physics_steps / PHYSICS_HZ
            writer.writerow({
                "update": update, "arena": arena, "physics_steps": physics_steps, "simulated_seconds": seconds,
                **EpisodeMetrics.csv_row(summary),
            })
            file.flush()
            print(
                f"[arena {arena} | update {update} | {seconds:.1f} s] {EpisodeMetrics.describe(summary)}",
                flush=True,
            )

        run_training(
            device,
            args.model,
            num_envs=num_envs,
            seed=seed,
            max_steps=max_seconds * PHYSICS_HZ,
            checkpoint_updates=checkpoint_updates,
            checkpoint=checkpoint,
            folder=folder,
            report=report,
            viz=viz,
        )


if __name__ == "__main__":
    main()
