import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Optional, Tuple


def _safe_mean(values: List[float]) -> float:
    return float(mean(values)) if values else 0.0


def _safe_std(values: List[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(stdev(values))


def _to_float_maybe(x: str) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def _metric_float(metrics: Dict, key: str, default: float = 0.0) -> float:
    try:
        return float(metrics.get(key, default))
    except Exception:
        return default


def _collect_metrics(results_root: Path) -> List[Dict]:
    rows = []
    for path in sorted(results_root.rglob("metrics.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        metrics = payload.get("metrics", {})
        protocol = "xview2" if "final_f1" in metrics else "binary"
        final_f1 = _metric_float(metrics, "final_f1", 0.0) if protocol == "xview2" else _metric_float(metrics, "f1", 0.0)
        row = {
            "path": str(path),
            "experiment_id": payload.get("experiment_id", path.parent.name),
            "fewshot_level": str(payload.get("fewshot_level", "unknown")),
            "seed": str(payload.get("seed", "unknown")),
            "setting": str(payload.get("setting", "unknown")),
            "synth_ratio": str(payload.get("synth_ratio", "")),
            "metric_protocol": protocol,
            "f1": final_f1,
            "final_f1": final_f1,
            "loc_f1": _metric_float(metrics, "loc_f1", 0.0),
            "dam_f1": _metric_float(metrics, "dam_f1", 0.0),
            "non": _metric_float(metrics, "non", 0.0),
            "minor": _metric_float(metrics, "minor", 0.0),
            "major": _metric_float(metrics, "major", 0.0),
            "destroyed": _metric_float(metrics, "destroyed", 0.0),
            "iou": _metric_float(metrics, "iou", 0.0),
            "precision": _metric_float(metrics, "precision", 0.0),
            "recall": _metric_float(metrics, "recall", 0.0),
            "accuracy": _metric_float(metrics, "accuracy", 0.0),
        }
        row["synth_ratio_float"] = _to_float_maybe(row["synth_ratio"])
        rows.append(row)
    return rows


def _aggregate(rows: List[Dict]) -> Dict[str, Dict]:
    grouped: Dict[Tuple[str, str, str], List[Dict]] = defaultdict(list)
    for row in rows:
        key = (row["fewshot_level"], row["setting"], row["synth_ratio"])
        grouped[key].append(row)

    out = {}
    for key, items in grouped.items():
        f1s = [x["f1"] for x in items]
        ious = [x["iou"] for x in items]
        precisions = [x["precision"] for x in items]
        recalls = [x["recall"] for x in items]
        accs = [x["accuracy"] for x in items]
        loc_f1s = [x["loc_f1"] for x in items]
        dam_f1s = [x["dam_f1"] for x in items]
        final_f1s = [x["final_f1"] for x in items]
        minor_f1s = [x["minor"] for x in items]
        major_f1s = [x["major"] for x in items]
        destroyed_f1s = [x["destroyed"] for x in items]

        out_key = "|".join(key)
        out[out_key] = {
            "fewshot_level": key[0],
            "setting": key[1],
            "synth_ratio": key[2],
            "num_runs": len(items),
            "f1_mean": _safe_mean(f1s),
            "f1_std": _safe_std(f1s),
            "final_f1_mean": _safe_mean(final_f1s),
            "final_f1_std": _safe_std(final_f1s),
            "loc_f1_mean": _safe_mean(loc_f1s),
            "loc_f1_std": _safe_std(loc_f1s),
            "dam_f1_mean": _safe_mean(dam_f1s),
            "dam_f1_std": _safe_std(dam_f1s),
            "minor_f1_mean": _safe_mean(minor_f1s),
            "major_f1_mean": _safe_mean(major_f1s),
            "destroyed_f1_mean": _safe_mean(destroyed_f1s),
            "iou_mean": _safe_mean(ious),
            "iou_std": _safe_std(ious),
            "precision_mean": _safe_mean(precisions),
            "recall_mean": _safe_mean(recalls),
            "accuracy_mean": _safe_mean(accs),
            "runs": items,
        }
    return out


def _group_f1(rows: List[Dict], fewshot: str, setting: str, synth_ratio: Optional[float] = None) -> List[float]:
    out = []
    for row in rows:
        if row["fewshot_level"] != fewshot:
            continue
        if row["setting"] != setting:
            continue
        if synth_ratio is not None:
            if row["synth_ratio_float"] is None:
                continue
            if abs(row["synth_ratio_float"] - synth_ratio) > 1e-9:
                continue
        out.append(row["f1"])
    return out


def _main_comparison_table(rows: List[Dict]) -> List[Dict]:
    levels = sorted({row["fewshot_level"] for row in rows})
    table = []
    for level in levels:
        base_f1 = _group_f1(rows, level, "real_only")
        mix_f1 = _group_f1(rows, level, "real_synth", synth_ratio=1.0)
        table.append(
            {
                "fewshot_level": level,
                "real_only_f1_mean": _safe_mean(base_f1),
                "real_only_f1_std": _safe_std(base_f1),
                "real_synth_f1_mean": _safe_mean(mix_f1),
                "real_synth_f1_std": _safe_std(mix_f1),
                "delta_f1": _safe_mean(mix_f1) - _safe_mean(base_f1),
                "real_only_runs": len(base_f1),
                "real_synth_runs": len(mix_f1),
            }
        )
    return table


def _ablation_table(rows: List[Dict], level: str = "5pct") -> List[Dict]:
    ratios = [0.5, 1.0, 2.0]
    table = []
    for ratio in ratios:
        f1s = []
        for row in rows:
            if row["fewshot_level"] != level:
                continue
            if row["synth_ratio_float"] is None:
                continue
            if abs(row["synth_ratio_float"] - ratio) > 1e-9:
                continue
            if row["setting"] not in {"real_synth", "real_synth_ablation"}:
                continue
            f1s.append(row["f1"])

        table.append(
            {
                "fewshot_level": level,
                "ratio": ratio,
                "f1_mean": _safe_mean(f1s),
                "f1_std": _safe_std(f1s),
                "num_runs": len(f1s),
            }
        )
    return table


def _to_markdown(main_table: List[Dict], ablation_table: List[Dict], aggregate: Dict[str, Dict], raw_rows: List[Dict]) -> str:
    lines = []
    lines.append("# Stage3 Result Summary")
    lines.append("")
    lines.append(f"Total metrics files: {len(raw_rows)}")
    lines.append("")

    lines.append("## Main Table (real-only vs real+synth 1:1)")
    lines.append("")
    lines.append("| fewshot | real-only FinalF1(mean±std) | real+synth FinalF1(mean±std) | delta | runs(real/mix) |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in main_table:
        lines.append(
            "| {fewshot_level} | {real_only_f1_mean:.4f}±{real_only_f1_std:.4f} | "
            "{real_synth_f1_mean:.4f}±{real_synth_f1_std:.4f} | {delta_f1:+.4f} | "
            "{real_only_runs}/{real_synth_runs} |".format(**row)
        )

    lines.append("")
    lines.append("## 5pct Ratio Ablation")
    lines.append("")
    lines.append("| ratio | F1(mean±std) | runs |")
    lines.append("|---:|---:|---:|")
    for row in ablation_table:
        lines.append(f"| {row['ratio']:.1f} | {row['f1_mean']:.4f}±{row['f1_std']:.4f} | {row['num_runs']} |")

    lines.append("")
    lines.append("## All Groups")
    lines.append("")
    lines.append("| fewshot | setting | synth_ratio | runs | FinalF1(mean±std) | LocF1(mean±std) | DamF1(mean±std) | IoU(mean±std) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for key in sorted(aggregate.keys()):
        row = aggregate[key]
        lines.append(
            f"| {row['fewshot_level']} | {row['setting']} | {row['synth_ratio']} | {row['num_runs']} | "
            f"{row['final_f1_mean']:.4f}±{row['final_f1_std']:.4f} | "
            f"{row['loc_f1_mean']:.4f}±{row['loc_f1_std']:.4f} | "
            f"{row['dam_f1_mean']:.4f}±{row['dam_f1_std']:.4f} | "
            f"{row['iou_mean']:.4f}±{row['iou_std']:.4f} |"
        )

    lines.append("")
    lines.append("## Raw Files")
    lines.append("")
    for row in sorted(raw_rows, key=lambda x: x["experiment_id"]):
        lines.append(
            f"- `{row['experiment_id']}` final_f1={row['final_f1']:.4f} loc_f1={row['loc_f1']:.4f} dam_f1={row['dam_f1']:.4f} ratio={row['synth_ratio']} path={row['path']}"
        )

    return "\n".join(lines) + "\n"


def parse_args():
    p = argparse.ArgumentParser(description="Summarize stage3 metrics")
    p.add_argument("--results_root", type=str, default="results/stage3/stage3_changeos_ablation_v2")
    p.add_argument("--output_json", type=str, default="results/stage3/stage3_changeos_ablation_v2/summary.json")
    p.add_argument("--output_md", type=str, default="results/stage3/stage3_changeos_ablation_v2/summary.md")
    return p.parse_args()


def main():
    args = parse_args()
    results_root = Path(args.results_root).resolve()
    rows = _collect_metrics(results_root)
    if not rows:
        raise SystemExit(f"no metrics.json found under {results_root}")

    aggregate = _aggregate(rows)
    main_table = _main_comparison_table(rows)
    ablation_table = _ablation_table(rows, level="5pct")

    payload = {
        "results_root": str(results_root),
        "num_files": len(rows),
        "main_table": main_table,
        "ablation_5pct": ablation_table,
        "aggregate": aggregate,
        "rows": rows,
    }

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(_to_markdown(main_table, ablation_table, aggregate, rows), encoding="utf-8")

    print(f"summary json: {output_json}")
    print(f"summary md: {output_md}")


if __name__ == "__main__":
    main()
