"""Evaluate checkpoints, watch a rover, and make reports."""

import argparse
import csv
import sys
import tomllib
from contextlib import ExitStack
from math import isfinite
from multiprocessing import get_context
from pathlib import Path
from pickle import UnpicklingError

from Simulation.RoverSimulation import (
    PHYSICS_HZ, VIDEO_SIZE, VideoRecorder, configure_runtime, evaluate_case, view,
)


_worker_settings = None


def _init_worker(backend, checkpoint, steps):
    global _worker_settings
    _worker_settings = (backend, checkpoint, steps)


def _evaluate_seed(seed):
    backend, checkpoint, steps = _worker_settings
    return evaluate_case(configure_runtime("cuda"), backend, checkpoint, seed, steps)


def evaluate_arguments(parser):
    parser.add_argument("checkpoint", type=Path, help="Path to a saved rover checkpoint.")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cpu", help="Simulation device (default: cpu).",
    )
    parser.add_argument(
        "--seed-start", type=int, default=10_000, help="First evaluation seed (default: 10000).",
    )
    parser.add_argument("--seeds", type=int, default=50, help="Number of consecutive seeds (default: 50).")
    parser.add_argument(
        "--seconds-per-seed", type=int, default=900, help="Simulated seconds per seed (default: 900).",
    )
    parser.add_argument("--workers", type=int, default=1, help="CUDA evaluation processes (default: 1).")
    parser.add_argument(
        "--output", type=Path, help="Path to a new evaluation CSV (default: evaluations/<model>.csv).",
    )


def evaluate(args, parser):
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
    from AIControllers.RoverLearning import EpisodeMetrics, checkpoint_model, load_checkpoint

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
        print(
            f"Evaluating {args.checkpoint} ({backend}) with {workers} worker(s). Metrics: {output}",
            flush=True,
        )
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
                        "seed": seed,
                        "simulated_seconds": args.seconds_per_seed,
                        **EpisodeMetrics.csv_row(summary),
                    })
                    file.flush()
                    for key in total:
                        total[key] += summary[key]
                    print(f"[seed {seed}] {EpisodeMetrics.describe(summary)}", flush=True)
        except KeyboardInterrupt:
            parser.exit(130, f"Evaluation stopped. Completed seeds are in {output}.\n")
        writer.writerow({
            "seed": "total",
            "simulated_seconds": args.seeds * args.seconds_per_seed,
            **EpisodeMetrics.csv_row(total),
        })
    print(f"[total] {EpisodeMetrics.describe(total)}", flush=True)


def watch_arguments(parser):
    parser.add_argument("checkpoint", type=Path, help="Path to a saved rover checkpoint.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--record", type=Path, metavar="PATH", help=f"Record the viewer to a {VIDEO_SIZE[1]}p MP4",
    )


def watch(args, parser):
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if args.record:
        if args.record.suffix.lower() != ".mp4":
            parser.error("--record needs an .mp4 path")
        if args.record.exists():
            parser.error(f"Recording already exists: {args.record}")

    recorder = VideoRecorder(args.record) if args.record else None
    try:
        view(args.device, args.checkpoint, recorder=recorder)
    except (ValueError, FileExistsError) as error:
        parser.exit(1, f"{error}\n")
    finally:
        if recorder:
            recorder.close()


OUTCOMES = (
    ("goal_pct", "Goals reached", "tab:green"),
    ("wall_pct", "Wall hits", "tab:red"),
    ("boulder_pct", "Boulder hits", "tab:orange"),
    ("hole_pct", "Hole entries", "tab:blue"),
    ("timeout_pct", "Time-outs", "tab:gray"),
)
LAST_UPDATE = 100


def plot_training(csv_path: Path) -> Path:
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    with csv_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"update", *(column for column, _, _ in OUTCOMES)}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
        rows = []
        for row in reader:
            update = int(row["update"])
            if 0 <= update <= LAST_UPDATE:
                rows.append((update, row))
        rows.sort(key=lambda entry: entry[0])

    title = csv_path.parent.name.upper()

    columns, labels, colors = zip(*OUTCOMES)
    updates = [update for update, _ in rows]
    percentages = []
    has_data = []
    for _, row in rows:
        values = [float(row[column] or "nan") for column in columns]
        total = sum(values)
        valid = isfinite(total) and total > 0
        has_data.append(valid)
        # Plot the share of all recorded outcomes. One attempt can count toward several hazards.
        percentages.append(
            [100 * value / total for value in values] if valid else [float("nan")] * len(columns)
        )

    figure = Figure(figsize=(11, 7), layout="constrained")
    axis = figure.subplots()
    axis.set_title(title)
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("Recorded outcomes (%)")
    axis.set_xlim(0, LAST_UPDATE)
    axis.set_ylim(0, 100)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.25)

    if any(has_data):
        axis.stackplot(updates, *zip(*percentages), labels=labels, colors=colors)
        for index, (previous, current, following) in enumerate(
            zip([False, *has_data[:-1]], has_data, [*has_data[1:], False])
        ):
            if previous or not current or following:
                continue
            # An isolated update has no neighboring point to give its area width.
            bottom = 0.0
            for value, color in zip(percentages[index], colors):
                axis.bar(updates[index], value, bottom=bottom, color=color)
                bottom += value
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncols=len(labels))
    else:
        axis.text(
            0.5, 0.5, "No completed attempts" if rows else "No updates in this range",
            transform=axis.transAxes, ha="center", va="center",
        )

    output = csv_path.with_name(f"{title}.png")
    figure.savefig(output, dpi=150)
    return output


def plot(args, parser) -> int:
    from AIControllers.RoverLearning import MODELS

    settings = Path(__file__).with_name("TrainingSettings.toml")
    try:
        with settings.open("rb") as file:
            output_dir = settings.parent / tomllib.load(file)["output_dir"]
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(f"{settings.name}: {error}")

    csv_paths = [path for model in MODELS if (path := output_dir / model / "training.csv").is_file()]
    if not csv_paths:
        print(f"No training.csv files found under {output_dir}", file=sys.stderr)
        return 1

    failed = False
    for csv_path in csv_paths:
        try:
            output = plot_training(csv_path)
        except (OSError, ValueError, TypeError, csv.Error) as error:
            print(f"{csv_path}: {error}", file=sys.stderr)
            failed = True
        else:
            print(f"Saved {output}")
    return int(failed)



COUNT_COLUMNS = ("attempts", "goal", "wall", "boulder", "hole", "timeout")
TABLE_HEADERS = (
    "Evaluation", "Goals / min", "Goal rate", "Attempts",
    "Wall hits", "Boulder hits", "Hole entries", "Time-outs",
)
CSV_HEADERS = (
    "evaluation", "goals_per_minute", "goal_rate_pct", "attempts",
    "wall_hits_pct", "boulder_hits_pct", "hole_entries_pct", "timeouts_pct",
)


def read_evaluation(path):
    cases = {}
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            return cases
        required = {"seed", "simulated_seconds", *COUNT_COLUMNS}
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

        for row in reader:
            if row["seed"] == "total":
                continue
            try:
                case = (int(row["seed"]), int(row["simulated_seconds"]))
                counts = tuple(int(row[column]) for column in COUNT_COLUMNS)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid evaluation data on line {reader.line_num}") from error
            if case in cases or case[1] <= 0 or min(counts) < 0 or max(counts[1:]) > counts[0]:
                raise ValueError(f"Invalid or duplicate evaluation case on line {reader.line_num}")
            cases[case] = counts
    return cases


def save_comparison(reports, matched_cases, output):
    from matplotlib.figure import Figure

    minutes = sum(seconds for _, seconds in matched_cases) / 60
    results = []
    for label, cases in reports:
        attempts, goals, *hazards = map(sum, zip(*(cases[case] for case in matched_cases)))
        rate = f"{100 * goals / attempts:.1f}" if attempts else ""
        hazard_rates = [f"{100 * count / attempts:.1f}" if attempts else "" for count in hazards]
        results.append((goals / minutes, label, rate, attempts, hazard_rates))
    results.sort(key=lambda result: (-result[0], result[1]))
    csv_rows = [
        [label, f"{goals_per_minute:.2f}", rate, attempts, *hazard_rates]
        for goals_per_minute, label, rate, attempts, hazard_rates in results
    ]
    rows = [
        [
            label,
            goals_per_minute,
            f"{rate}%" if rate else "n/a",
            f"{attempts:,}",
            *(f"{hazard_rate}%" if hazard_rate else "n/a" for hazard_rate in hazard_rates),
        ]
        for label, goals_per_minute, rate, attempts, *hazard_rates in csv_rows
    ]

    label_width = max(24, *(len(label) for label, _ in reports))
    figure = Figure(figsize=(9.5 + label_width * 0.08, 2.1 + 0.36 * len(rows)), facecolor="white")
    axis = figure.add_axes((0.03, 0.26, 0.94, 0.52))
    axis.set_axis_off()
    axis.set_title("Rover evaluation comparison", loc="left", fontsize=19, fontweight="bold", y=1.14)
    axis.text(
        0, 1.06, f"{len(matched_cases):,} matched seed runs · {minutes:g} simulated minutes per report",
        transform=axis.transAxes, color="#475569", fontsize=11,
    )
    widths = [label_width, 12, 11, 10, 10, 12, 12, 10]
    table = axis.table(
        cellText=rows, colLabels=TABLE_HEADERS, cellLoc="center",
        colWidths=[width / sum(widths) for width in widths], bbox=(0, 0, 1, 1),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if row == 0:
            cell.set_facecolor("#17334a")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#f1f5f9" if row % 2 else "#e2e8f0")
            if column in (1, 2):
                cell.set_text_props(weight="bold")
        if column == 0:
            cell.set_text_props(ha="left")
    figure.text(
        0.03, 0.11,
        "Rates use completed attempts. An attempt can register multiple hazards.",
        color="#475569", fontsize=10,
    )
    figure.savefig(output, dpi=150)
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_HEADERS)
        writer.writerows(csv_rows)


def compare_arguments(parser):
    parser.add_argument("reports", type=Path, nargs="*", help="CSV reports (default: all evaluations/*.csv).")


def compare(args, parser):
    directory = Path(__file__).resolve().parent / "evaluations"
    output = directory / "comparison.png"
    csv_output = output.with_suffix(".csv")
    reports = []
    for path in args.reports or sorted(path for path in directory.glob("*.csv") if path != csv_output):
        try:
            cases = read_evaluation(path)
        except (OSError, ValueError, csv.Error) as error:
            parser.error(f"{path}: {error}")
        if cases:
            reports.append((path.stem.upper(), cases))
        else:
            print(f"Skipping {path.name}: no completed seed runs.", file=sys.stderr)

    if len(reports) < 2:
        parser.error("At least two evaluation CSVs with completed seed runs are required.")
    # Compare only cases with the same seed and duration in every report.
    matched_cases = set.intersection(*(set(cases) for _, cases in reports))
    if not matched_cases:
        parser.error("No common seed and duration pairs. Select reports from the same evaluation protocol.")

    directory.mkdir(exist_ok=True)
    save_comparison(reports, matched_cases, output)
    print(f"Saved {output}")
    print(f"Saved {csv_output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    evaluate_parser = commands.add_parser("evaluate", help="Score a checkpoint on fixed seeds.")
    evaluate_arguments(evaluate_parser)
    evaluate_parser.set_defaults(run=evaluate, command_parser=evaluate_parser)

    watch_parser = commands.add_parser("watch", help="Watch a checkpoint drive the rover.")
    watch_arguments(watch_parser)
    watch_parser.set_defaults(run=watch, command_parser=watch_parser)

    plot_parser = commands.add_parser("plot", help="Plot saved training results.")
    plot_parser.set_defaults(run=plot, command_parser=plot_parser)

    compare_parser = commands.add_parser("compare", help="Compare evaluation reports.")
    compare_arguments(compare_parser)
    compare_parser.set_defaults(run=compare, command_parser=compare_parser)

    args = parser.parse_args()
    return args.run(args, args.command_parser)


if __name__ == "__main__":
    sys.exit(main())
