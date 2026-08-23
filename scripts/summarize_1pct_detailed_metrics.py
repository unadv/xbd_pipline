#!/usr/bin/env python3
"""Collect paper-ready metrics for the 1% real-only/FLUX experiments."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/paper"
DETAIL_CSV = OUT_DIR / "1pct_detailed_metrics.csv"
SUMMARY_MD = OUT_DIR / "1pct_detailed_metrics.md"

METRIC_COLUMNS = {
    "step": "step",
    "loc_f1": "hold/loc_f1",
    "dam_f1": "hold/dam_f1",
    "overall_f1": "hold/final_f1",
    "f1_no_damage": "hold/non",
    "f1_minor": "hold/minor",
    "f1_major": "hold/major",
    "f1_destroyed": "hold/destroyed",
}


def read_expected(path: Path, key_fields: tuple[str, ...]) -> dict[tuple[str, ...], float]:
    with path.open(encoding="utf-8") as handle:
        return {
            tuple(row[key] for key in key_fields): float(row["overall"])
            for row in csv.DictReader(handle)
        }


def best_metrics(model_dir: Path) -> dict[str, float | int]:
    score_path = model_dir / "hold_tracked_scores.csv"
    if not score_path.is_file():
        raise FileNotFoundError(score_path)
    with score_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"No tracked scores in {score_path}")
    row = max(rows, key=lambda item: float(item[METRIC_COLUMNS["overall_f1"]]))
    result: dict[str, float | int] = {}
    for output_name, input_name in METRIC_COLUMNS.items():
        result[output_name] = int(row[input_name]) if output_name == "step" else float(row[input_name])
    return result


def main() -> None:
    runs: list[dict[str, str | int | float]] = []
    real_a = read_expected(ROOT / "logs/real_anchor_results.csv", ("ratio", "seed"))
    flux_a = read_expected(ROOT / "logs/fewshot_flux_results.csv", ("seed",))

    for seed in (42, 43, 44):
        runs.append(
            {
                "split": "splitA",
                "arm": "real",
                "seed": seed,
                "model_dir": f"output/stage3/real_1_s{seed}",
                "expected": real_a[("1", str(seed))],
            }
        )
        runs.append(
            {
                "split": "splitA",
                "arm": "flux",
                "seed": seed,
                "model_dir": f"output/stage3/fewshot_flux_g1_s{seed}",
                "expected": flux_a[(str(seed),)],
            }
        )

    cross_path = ROOT / "logs/fewshot_split_robust_results.csv"
    if cross_path.is_file():
        with cross_path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                runs.append(
                    {
                        "split": row["split"],
                        "arm": row["arm"],
                        "seed": int(row["train_seed"]),
                        "model_dir": row["model_dir"],
                        "expected": float(row["overall"]),
                    }
                )

    detailed = []
    for run in runs:
        metrics = best_metrics(ROOT / str(run["model_dir"]))
        expected = float(run["expected"])
        if abs(float(metrics["overall_f1"]) - expected) > 1e-9:
            raise RuntimeError(
                f"Overall mismatch for {run['model_dir']}: "
                f"tracked={metrics['overall_f1']} expected={expected}"
            )
        detailed.append(
            {
                "split": run["split"],
                "arm": run["arm"],
                "seed": run["seed"],
                **metrics,
                "model_dir": run["model_dir"],
            }
        )

    detailed.sort(key=lambda row: (str(row["split"]), int(row["seed"]), str(row["arm"])))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = list(detailed[0])
    with DETAIL_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(detailed)

    grouped: dict[tuple[str, str], list[dict[str, str | int | float]]] = defaultdict(list)
    for row in detailed:
        grouped[(str(row["split"]), str(row["arm"]))].append(row)

    lines = [
        "# 1% few-shot detailed metrics",
        "",
        "All metrics are taken from the best Overall F1 row in each run's "
        "`hold_tracked_scores.csv` and checked against the experiment registry.",
        "",
        "| Split | Arm | n | Overall F1 | Loc F1 | Damage F1 | No damage | Minor | Major | Destroyed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    metric_names = (
        "overall_f1",
        "loc_f1",
        "dam_f1",
        "f1_no_damage",
        "f1_minor",
        "f1_major",
        "f1_destroyed",
    )
    for (split_name, arm), rows in sorted(grouped.items()):
        formatted = []
        for metric_name in metric_names:
            values = [float(row[metric_name]) for row in rows]
            if len(values) == 1:
                formatted.append(f"{values[0]:.4f}")
            else:
                formatted.append(f"{mean(values):.4f} ± {pstdev(values):.4f}")
        lines.append(
            f"| {split_name} | {arm} | {len(rows)} | " + " | ".join(formatted) + " |"
        )

    lines.extend(
        [
            "",
            "## Paired Overall F1 gains",
            "",
            "| Split | Seed | Real | +FLUX | Gain |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    by_key = {(str(row["split"]), int(row["seed"]), str(row["arm"])): row for row in detailed}
    for split_name in sorted({str(row["split"]) for row in detailed}):
        seeds = sorted({int(row["seed"]) for row in detailed if row["split"] == split_name})
        for seed in seeds:
            real = by_key.get((split_name, seed, "real"))
            flux = by_key.get((split_name, seed, "flux"))
            if real and flux:
                real_f1 = float(real["overall_f1"])
                flux_f1 = float(flux["overall_f1"])
                lines.append(
                    f"| {split_name} | {seed} | {real_f1:.4f} | {flux_f1:.4f} | {flux_f1-real_f1:+.4f} |"
                )

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {DETAIL_CSV}")
    print(f"Wrote {SUMMARY_MD}")


if __name__ == "__main__":
    main()
