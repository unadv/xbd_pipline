import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

METRICS = [
    ("mask_psnr", "Mask PSNR", "higher"),
    ("mask_ssim", "Mask SSIM", "higher"),
    ("mask_l1", "Mask L1", "lower"),
    ("crop_psnr", "Crop PSNR", "higher"),
    ("crop_ssim", "Crop SSIM", "higher"),
    ("global_psnr", "Global PSNR", "higher"),
    ("global_ssim", "Global SSIM", "higher"),
]


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return ROOT / path


def _run(cmd):
    print(" ".join(str(x) for x in cmd), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=str(ROOT), check=True)


def _discover_steps(run_root: Path):
    ckpt_root = run_root / "lora_checkpoints"
    if not ckpt_root.exists():
        return []
    steps = []
    for path in ckpt_root.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        try:
            steps.append(int(path.name.split("-")[-1]))
        except ValueError:
            continue
    return sorted(set(steps))


def _metrics_means(metrics_json: Path):
    payload = json.loads(metrics_json.read_text(encoding="utf-8"))
    summary = payload.get("summary", {})
    out = {}
    for key, value in summary.items():
        if isinstance(value, dict) and "mean" in value:
            out[key] = value["mean"]
    return out


def _write_points(rows, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "metric_convergence_points.json"
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = output_dir / "metric_convergence_points.csv"
    fieldnames = ["label", "step", "metrics_json"] + [key for key, _, _ in METRICS]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _plot(rows, output_dir: Path):
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 10), dpi=160)
    axes = axes.reshape(-1)
    for ax, (key, title, direction) in zip(axes, METRICS):
        points = [(row["step"], row.get(key), row["label"]) for row in rows if row.get(key) is not None]
        xs = [x for x, _, _ in points]
        ys = [y for _, y, _ in points]
        labels = [label for _, _, label in points]
        ax.plot(xs, ys, marker="o", linewidth=2)
        for x, y, label in zip(xs, ys, labels):
            ax.annotate(label, (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
        ax.set_title(f"{title} ({direction})")
        ax.set_xlabel("optimizer step")
        ax.grid(True, alpha=0.25)
    for ax in axes[len(METRICS) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "metric_convergence_curves.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Evaluate LoRA checkpoints on a fixed inpainting validation set.")
    p.add_argument("--run_name", required=True)
    p.add_argument("--run_root", required=True)
    p.add_argument("--base_model", default="weights/base/stable-diffusion-inpainting")
    p.add_argument("--data_root", default="data_store/stage1/processed/stage1_building_mix")
    p.add_argument("--metadata_path", default="data_store/stage1/processed/stage1_building_mix/metadata_balanced2500.jsonl")
    p.add_argument("--output_root", default="results/evaluation")
    p.add_argument("--plot_dir", default=None)
    p.add_argument("--steps", nargs="*", type=int, default=None)
    p.add_argument("--include_final", action="store_true")
    p.add_argument("--split", default="val")
    p.add_argument("--max_samples", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_inference_steps", type=int, default=30)
    p.add_argument("--guidance_scale", type=float, default=1.0)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--mixed_precision", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--prompt", default="aerial satellite image of buildings")
    p.add_argument("--stratify_field", default="dataset")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    run_root = _resolve(args.run_root)
    steps = args.steps if args.steps is not None else _discover_steps(run_root)
    if not steps and not args.include_final:
        raise SystemExit(f"no lora checkpoints found under {run_root / 'lora_checkpoints'}")

    eval_items = []
    for step in steps:
        lora_path = run_root / "lora_checkpoints" / f"checkpoint-{step}" / "pytorch_lora_weights.safetensors"
        if not lora_path.exists():
            raise FileNotFoundError(lora_path)
        eval_items.append((f"{step}", step, lora_path))
    if args.include_final:
        final_path = run_root / "final" / "pytorch_lora_weights.safetensors"
        if not final_path.exists():
            raise FileNotFoundError(final_path)
        final_step = max(steps) if steps else 0
        eval_items.append(("final", final_step, final_path))

    rows = []
    for label, step, lora_path in eval_items:
        eval_dir = _resolve(args.output_root) / f"{args.run_name}_{label}_val{args.max_samples}"
        metrics_json = eval_dir / "metrics.json"
        if args.overwrite or not metrics_json.exists():
            _run(
                [
                    sys.executable,
                    "scripts/generate_stage2_inpaint_eval_outputs.py",
                    "--base_model",
                    args.base_model,
                    "--stage2_lora_path",
                    str(lora_path.relative_to(ROOT)),
                    "--data_root",
                    args.data_root,
                    "--metadata_path",
                    args.metadata_path,
                    "--output_dir",
                    str(eval_dir.relative_to(ROOT)),
                    "--split",
                    args.split,
                    "--max_samples",
                    args.max_samples,
                    "--seed",
                    args.seed,
                    "--num_inference_steps",
                    args.num_inference_steps,
                    "--guidance_scale",
                    args.guidance_scale,
                    "--strength",
                    args.strength,
                    "--resolution",
                    args.resolution,
                    "--mixed_precision",
                    args.mixed_precision,
                    "--prompt",
                    args.prompt,
                    "--stratify_field",
                    args.stratify_field,
                    "--overwrite",
                    args.overwrite,
                ]
            )
            _run(
                [
                    sys.executable,
                    "scripts/eval_inpaint_outputs.py",
                    "--eval_index",
                    str((eval_dir / "eval_index.jsonl").relative_to(ROOT)),
                    "--output_json",
                    str(metrics_json.relative_to(ROOT)),
                    "--device",
                    args.device,
                ]
            )
        row = {"label": label, "step": step, "metrics_json": str(metrics_json.relative_to(ROOT))}
        row.update(_metrics_means(metrics_json))
        rows.append(row)

    rows.sort(key=lambda x: (x["step"], x["label"]))
    plot_dir = _resolve(args.plot_dir) if args.plot_dir else _resolve(args.output_root) / f"{args.run_name}_checkpoint_convergence"
    _write_points(rows, plot_dir)
    _plot(rows, plot_dir)
    print(f"wrote {plot_dir / 'metric_convergence_curves.png'}")
    print(f"wrote {plot_dir / 'metric_convergence_points.csv'}")


if __name__ == "__main__":
    main()
