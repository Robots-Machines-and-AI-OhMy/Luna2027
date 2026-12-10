"""Compare rover evaluation reports on seeds run for the same duration."""

import argparse
import csv
import sys
from pathlib import Path

from matplotlib.figure import Figure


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
    with path.open(newline="", encoding="utf-8-sig") as file:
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
        [label, goals_per_minute, f"{rate}%" if rate else "n/a", f"{attempts:,}",
         *(f"{hazard_rate}%" if hazard_rate else "n/a" for hazard_rate in hazard_rates)]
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


def main():
    directory = Path(__file__).resolve().parent / "evaluations"
    output = directory / "comparison.png"
    csv_output = output.with_suffix(".csv")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="*", help="CSV reports (default: all evaluations/*.csv).")
    args = parser.parse_args()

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
    matched_cases = set.intersection(*(set(cases) for _, cases in reports))
    if not matched_cases:
        parser.error("No common seed and duration pairs. Select reports from the same evaluation protocol.")

    directory.mkdir(exist_ok=True)
    save_comparison(reports, matched_cases, output)
    print(f"Saved {output}")
    print(f"Saved {csv_output}")


if __name__ == "__main__":
    main()
