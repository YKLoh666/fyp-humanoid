"""Export nine-subject temporal metrics and paired contrasts from frozen results."""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

METHODS = ("raw", "savgol", "one_euro", "stabilized", "refined")
METRICS = (
    "mpjpe20",
    "velocity",
    "acceleration",
    "wrist_velocity",
    "wrist_acceleration",
    "wrist_speed_ratio",
)


def parse_number(value: str) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def read_subjects(path: Path):
    rows = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["subset"] != "detected" or row["method"] not in METHODS:
                continue
            rows[(row["subject"], row["method"])] = {
                metric: parse_number(row.get(metric, "")) for metric in METRICS
            }
    subjects = sorted({subject for subject, _ in rows})
    return rows, subjects


def write_analysis(rows, subjects, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "temporal_methods.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        fields = ["method", "subjects", *METRICS]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for method in METHODS:
            complete = [
                rows[(subject, method)]
                for subject in subjects
                if (subject, method) in rows
                and all(rows[(subject, method)][metric] is not None for metric in METRICS)
            ]
            if len(complete) != 9:
                raise ValueError(
                    f"{method}: expected 9 complete test subjects, found {len(complete)}"
                )
            writer.writerow(
                {
                    "method": method,
                    "subjects": len(complete),
                    **{
                        metric: sum(row[metric] for row in complete) / len(complete)
                        for metric in METRICS
                    },
                }
            )

    paired_path = output / "temporal_paired_vs_raw.csv"
    with paired_path.open("w", newline="", encoding="utf-8") as stream:
        fields = ["method", "metric", "subjects", "change_vs_raw", "ci95_low", "ci95_high"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        rng = random.Random(42)
        for method in METHODS[1:]:
            for metric in METRICS:
                changes = [
                    rows[(subject, method)][metric] - rows[(subject, "raw")][metric]
                    for subject in subjects
                    if (subject, method) in rows and (subject, "raw") in rows
                ]
                if len(changes) != 9:
                    raise ValueError(f"{method}/{metric}: expected 9 paired subjects")
                draws = [
                    sum(rng.choice(changes) for _ in changes) / len(changes) for _ in range(2000)
                ]
                writer.writerow(
                    {
                        "method": method,
                        "metric": metric,
                        "subjects": len(changes),
                        "change_vs_raw": sum(changes) / len(changes),
                        "ci95_low": percentile(draws, 0.025),
                        "ci95_high": percentile(draws, 0.975),
                    }
                )
    return summary_path, paired_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subjects",
        type=Path,
        default=Path("work/cross_subject/subjects.csv"),
        help="subject-level rows from the frozen three-fold evaluation",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("work/report_additions/temporal"),
    )
    args = parser.parse_args()
    if not args.subjects.is_file():
        parser.error(f"subject results not found: {args.subjects}")
    rows, subjects = read_subjects(args.subjects)
    summary, paired = write_analysis(rows, subjects, args.output)
    print(f"Wrote {summary}")
    print(f"Wrote {paired}")


if __name__ == "__main__":
    main()
