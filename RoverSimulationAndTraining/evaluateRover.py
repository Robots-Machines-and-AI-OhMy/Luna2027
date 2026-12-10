"""Score a rover checkpoint on fixed, single-rover simulation runs."""

import argparse
import csv
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path
from pickle import UnpicklingError

from Simulation.runRover import PHYSICS_HZ, configure_runtime, evaluate_case


_worker_settings = None


def _init_worker(backend, checkpoint, steps):
    global _worker_settings
    _worker_settings = (backend, checkpoint, steps)


def _evaluate_seed(seed):
    backend, checkpoint, steps = _worker_settings
    return evaluate_case(configure_runtime("cuda"), backend, checkpoint, seed, steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to a saved rover checkpoint.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Simulation device (default: cpu).")
    parser.add_argument("--seed-start", type=int, default=10_000, help="First evaluation seed (default: 10000).")
    parser.add_argument("--seeds", type=int, default=50, help="Number of consecutive seeds (default: 50).")
    parser.add_argument("--seconds-per-seed", type=int, default=900, help="Simulated seconds per seed (default: 900).")
    parser.add_argument("--workers", type=int, default=1, help="CUDA evaluation processes (default: 1).")
    parser.add_argument("--output", type=Path, help="Path to a new evaluation CSV (default: evaluations/<model>.csv).")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if args.seeds < 1 or not 0 <= args.seed_start <= 2**31 - args.seeds:
        parser.error("Use a positive seed count and seeds in the range 0 through 2147483647.")
    if args.seconds_per_seed < 1:
        parser.error("--seconds-per-seed must be positive.")
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if args.workers > 1 and args.device != "cuda":
        parser.error("--workers greater than 1 requires --device cuda.")
    if args.output is not None and args.output.exists():
        parser.error(f"Evaluation output already exists: {args.output}")

    try:
        device = configure_runtime(args.device)
    except RuntimeError as error:
        parser.exit(1, f"Could not configure {args.device} evaluation: {error}\n")
    from AIControllers.checkpoints import checkpoint_model, load_checkpoint
    from AIControllers.episodes import EpisodeMetrics

    try:
        checkpoint = load_checkpoint(args.checkpoint)
    except (OSError, EOFError, UnpicklingError, RuntimeError, ValueError) as error:
        parser.error(f"Could not load checkpoint {args.checkpoint}: {error}")
    backend = checkpoint_model(checkpoint)
    output = args.output or Path(__file__).with_name("evaluations") / f"{backend}.csv"
    steps = args.seconds_per_seed * PHYSICS_HZ
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    workers = min(args.workers, len(seeds))
    total = dict.fromkeys(("attempts", *EpisodeMetrics.OUTCOMES), 0)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        file = output.open("x", newline="", encoding="utf-8")
    except OSError as error:
        parser.exit(1, f"Could not create evaluation output {output}: {error.strerror}\n")

    with file:
        print(f"Evaluating {args.checkpoint} ({backend}) with {workers} worker(s). Metrics: {output}", flush=True)
        fields = ["seed", "simulated_seconds", *EpisodeMetrics.csv_row(total)]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        file.flush()
        try:
            with ExitStack() as stack:
                if workers == 1:
                    results = (evaluate_case(device, backend, checkpoint, seed, steps) for seed in seeds)
                else:
                    pool = stack.enter_context(get_context("spawn").Pool(
                        workers, initializer=_init_worker,
                        initargs=(backend, checkpoint, steps),
                    ))
                    results = pool.imap(_evaluate_seed, seeds)
                for seed, summary in zip(seeds, results):
                    writer.writerow({
                        "seed": seed, "simulated_seconds": args.seconds_per_seed, **EpisodeMetrics.csv_row(summary),
                    })
                    file.flush()
                    for key in total:
                        total[key] += summary[key]
                    print(f"[seed {seed}] {EpisodeMetrics.describe(summary)}", flush=True)
        except KeyboardInterrupt:
            parser.exit(130, f"Evaluation stopped. Completed seeds are in {output}.\n")
        writer.writerow({
            "seed": "total", "simulated_seconds": args.seeds * args.seconds_per_seed, **EpisodeMetrics.csv_row(total),
        })
    print(f"[total] {EpisodeMetrics.describe(total)}", flush=True)


if __name__ == "__main__":
    main()
