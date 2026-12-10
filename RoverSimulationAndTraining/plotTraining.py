"""Plot outcome percentages for PPO updates 0 through 100 in each training.csv."""

import csv
import sys
from math import isfinite
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


OUTCOMES = (
    ("goal_pct", "Goals reached", "tab:green"),
    ("wall_pct", "Wall hits", "tab:red"),
    ("boulder_pct", "Boulder hits", "tab:orange"),
    ("hole_pct", "Hole entries", "tab:blue"),
    ("timeout_pct", "Time-outs", "tab:gray"),
)
LAST_UPDATE = 100


def plot_training(csv_path: Path, root: Path) -> Path:
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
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

    relative_path = csv_path.relative_to(root)
    model = csv_path.parent.name
    if len(relative_path.parts) >= 3 and relative_path.parts[0] in {"checkpoints", "runs"}:
        model = relative_path.parts[1]
    title = model.upper()

    columns, labels, colors = zip(*OUTCOMES)
    updates = [update for update, _ in rows]
    percentages = []
    has_data = []
    for _, row in rows:
        values = [float(row[column] or "nan") for column in columns]
        total = sum(values)
        valid = isfinite(total) and total > 0
        has_data.append(valid)
        # One attempt can record multiple hazards, so use the total recorded outcomes.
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


def main() -> int:
    root = Path(__file__).resolve().parent
    csv_paths = sorted(root.rglob("training.csv"))
    if not csv_paths:
        print(f"No training.csv files found under {root}", file=sys.stderr)
        return 1

    failed = False
    for csv_path in csv_paths:
        try:
            output = plot_training(csv_path, root)
        except (OSError, ValueError, TypeError, csv.Error) as error:
            print(f"{csv_path.relative_to(root)}: {error}", file=sys.stderr)
            failed = True
        else:
            print(f"Saved {output.relative_to(root)}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
