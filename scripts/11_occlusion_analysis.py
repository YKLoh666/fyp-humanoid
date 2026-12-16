"""Summarise temporal metrics by clear/occluded visibility."""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path


METHODS = ("raw", "savgol", "one_euro", "stabilized", "refined")
SUBSETS = ("clear_detected", "occluded_detected")
METRICS = (
    "mpjpe20",
    "velocity",
    "acceleration",
    "wrist_mm",
    "wrist_velocity",
    "wrist_acceleration",
    "wrist_speed_ratio",
)


def number(value: str) -> float | None:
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
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def load_subject_rows(path: Path):
    rows = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["method"] not in METHODS or row["subset"] not in SUBSETS:
                continue
            rows[(row["subject"], row["method"], row["subset"])] = {
                metric: number(row.get(metric, "")) for metric in METRICS
            }
    return rows


def aggregate(rows, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "occlusion_methods.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        columns = ["method", "subset", "subjects"] + list(METRICS)
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for method in METHODS:
            for subset in SUBSETS:
                data = [
                    rows[key]
                    for key in sorted(rows)
                    if key[1:] == (method, subset)
                ]
                data = [row for row in data if all(row[m] is not None for m in METRICS)]
                result = {"method": method, "subset": subset}
                result["subjects"] = len(data)
                for metric in METRICS:
                    values = [row[metric] for row in data if row[metric] is not None]
                    result[metric] = sum(values) / len(values) if values else ""
                writer.writerow(result)

    paired_path = output / "occlusion_paired_contrasts.csv"
    with paired_path.open("w", newline="", encoding="utf-8") as stream:
        columns = ["method", "metric", "subjects", "occluded_minus_clear", "ci95_low", "ci95_high"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        rng = random.Random(42)
        for method in METHODS:
            for metric in METRICS:
                pairs = []
                for subject in sorted({key[0] for key in rows}):
                    clear = rows.get((subject, method, "clear_detected"), {}).get(metric)
                    occluded = rows.get((subject, method, "occluded_detected"), {}).get(metric)
                    if clear is not None and occluded is not None:
                        pairs.append(occluded - clear)
                if not pairs:
                    continue
                bootstrap = [
                    sum(rng.choice(pairs) for _ in pairs) / len(pairs)
                    for _ in range(2000)
                ]
                writer.writerow(
                    {
                        "method": method,
                        "metric": metric,
                        "subjects": len(pairs),
                        "occluded_minus_clear": sum(pairs) / len(pairs),
                        "ci95_low": percentile(bootstrap, 0.025),
                        "ci95_high": percentile(bootstrap, 0.975),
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
        default=Path("work/report_additions/occlusion"),
    )
    args = parser.parse_args()
    if not args.subjects.is_file():
        parser.error(f"subject results not found: {args.subjects}")
    summary, paired = aggregate(load_subject_rows(args.subjects), args.output)
    print(f"Wrote {summary}")
    print(f"Wrote {paired}")


if __name__ == "__main__":
    main()
