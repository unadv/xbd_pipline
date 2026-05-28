import argparse
import csv
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except Exception:
        return str(path).replace("\\", "/")


def _load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _last_scalar(csv_path: Path):
    if not csv_path.exists():
        return None
    last = None
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            last = row
    if not last:
        return None
    return {
        "step": int(float(last["step"])),
        "value": float(last["value"]),
    }


def _metric_table(metrics):
    if not metrics:
        return ["metrics.json not found yet."]
    agg = metrics.get("summary") or metrics.get("aggregate_metrics") or metrics.get("metrics") or {}
    dist = metrics.get("distribution_metrics") or {}
    rows = []
    for key in [
        "global_psnr",
        "global_ssim",
        "mask_psnr",
        "mask_ssim",
        "crop_psnr",
        "crop_ssim",
        "condition_crop_psnr",
        "condition_crop_ssim",
    ]:
        value = agg.get(key)
        if isinstance(value, dict):
            value = value.get("mean")
        if isinstance(value, (int, float)):
            rows.append((key, f"{value:.6f}"))
    if dist:
        for key, value in dist.items():
            if isinstance(value, (int, float)):
                rows.append((f"distribution.{key}", f"{value:.6f}"))
            elif isinstance(value, str):
                rows.append((f"distribution.{key}", value))
    if not rows:
        return ["No scalar metrics parsed from metrics.json."]
    out = ["| metric | value |", "| --- | ---: |"]
    out.extend(f"| `{k}` | {v} |" for k, v in rows)
    return out


def main():
    parser = argparse.ArgumentParser(description="Write a compact Markdown report for a LoRA Stage1 run.")
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--curve_dir", required=True)
    parser.add_argument("--eval_dir", required=True)
    parser.add_argument("--report_path", required=True)
    args = parser.parse_args()

    config_path = (ROOT / args.config).resolve()
    output_dir = (ROOT / args.output_dir).resolve()
    curve_dir = (ROOT / args.curve_dir).resolve()
    eval_dir = (ROOT / args.eval_dir).resolve()
    report_path = (ROOT / args.report_path).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    metrics = _load_json(eval_dir / "metrics.json")
    generation = _load_json(eval_dir / "generation_summary.json")
    last_loss = _last_scalar(curve_dir / "loss.csv")
    last_lr = _last_scalar(curve_dir / "lr.csv")
    panels = sorted((eval_dir / "panels").glob("*_panel.png"))[:8]

    eff_batch = int(cfg.get("train_batch_size", 1)) * int(cfg.get("gradient_accumulation_steps", 1))
    max_steps = int(cfg.get("max_train_steps", 0))
    sample_visits = eff_batch * max_steps
    dataset_size = 7500
    epoch_equiv = sample_visits / dataset_size if dataset_size else 0

    lines = [
        f"# {args.run_name}",
        "",
        "## Run",
        "",
        f"- Config: `{_rel(config_path)}`",
        f"- Output: `{_rel(output_dir)}`",
        f"- Final LoRA: `{_rel(output_dir / 'final' / 'pytorch_lora_weights.safetensors')}`",
        f"- Rank: `{cfg.get('rank')}`",
        f"- Effective batch: `{eff_batch}` samples/optimizer step",
        f"- Steps: `{max_steps}`",
        f"- Sample visits: `{sample_visits}`",
        f"- Epoch equivalent on balanced2500: `{epoch_equiv:.2f}`",
        "",
        "## Curves",
        "",
        f"- Loss curve: `{_rel(curve_dir / 'loss.png')}`",
        f"- LR curve: `{_rel(curve_dir / 'lr.png')}`",
    ]
    if last_loss:
        lines.append(f"- Last loss: `{last_loss['value']:.6f}` at step `{last_loss['step']}`")
    if last_lr:
        lines.append(f"- Last lr: `{last_lr['value']:.8f}` at step `{last_lr['step']}`")

    lines.extend(
        [
            "",
            f"![loss]({_rel(curve_dir / 'loss.png')})",
            "",
            f"![lr]({_rel(curve_dir / 'lr.png')})",
            "",
            "## Evaluation",
            "",
            f"- Eval dir: `{_rel(eval_dir)}`",
            f"- Eval samples: `{(generation or {}).get('rows', 'unknown')}`",
            f"- Metrics: `{_rel(eval_dir / 'metrics.json')}`",
            "",
        ]
    )
    lines.extend(_metric_table(metrics))
    lines.extend(["", "## Visual Samples", ""])
    if panels:
        for panel in panels:
            lines.append(f"![{panel.stem}]({_rel(panel)})")
            lines.append("")
    else:
        lines.append("No panel images found yet.")
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {_rel(report_path)}")


if __name__ == "__main__":
    main()
