import argparse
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
    ("mask_lpips", "Mask LPIPS", "lower"),
    ("crop_psnr", "Crop PSNR", "higher"),
    ("crop_ssim", "Crop SSIM", "higher"),
    ("crop_lpips", "Crop LPIPS", "lower"),
    ("crop_fid", "Crop FID", "lower"),
    ("crop_kid_mean", "Crop KID", "lower"),
    ("crop_cmmd", "Crop CMMD", "lower"),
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
    out = []
    for path in (run_root / "lora_checkpoints").glob("checkpoint-*"):
        weight = path / "pytorch_lora_weights.safetensors"
        if not weight.exists():
            continue
        try:
            out.append(int(path.name.split("-")[-1]))
        except ValueError:
            continue
    return sorted(set(out))


def _count_generated(eval_dir: Path) -> int:
    return len(list((eval_dir / "generated").glob("*.png")))


def _load_means(metrics_json: Path):
    payload = json.loads(metrics_json.read_text(encoding="utf-8"))
    summary = payload.get("summary", {})
    dist = payload.get("distribution_metrics", {})
    out = {}
    for key, value in summary.items():
        if isinstance(value, dict) and isinstance(value.get("mean"), (int, float)):
            out[key] = value["mean"]
    crop_dist = dist.get("crop", {})
    if isinstance(crop_dist, dict) and crop_dist.get("status") == "ok":
        if isinstance(crop_dist.get("fid"), (int, float)):
            out["crop_fid"] = crop_dist["fid"]
        if isinstance(crop_dist.get("kid_mean"), (int, float)):
            out["crop_kid_mean"] = crop_dist["kid_mean"]
    crop_cmmd = dist.get("cmmd_crop", {})
    if isinstance(crop_cmmd, dict) and crop_cmmd.get("status") == "ok":
        if isinstance(crop_cmmd.get("cmmd"), (int, float)):
            out["crop_cmmd"] = crop_cmmd["cmmd"]
    return out


def _plot(rows, plot_dir: Path):
    plot_dir.mkdir(parents=True, exist_ok=True)
    cols = 3
    rows_n = (len(METRICS) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(13.5, 3.3 * rows_n), dpi=160)
    axes = axes.reshape(-1)
    for ax, (key, title, direction) in zip(axes, METRICS):
        xs = [row["step"] for row in rows if row.get(key) is not None]
        ys = [row[key] for row in rows if row.get(key) is not None]
        labels = [row["label"] for row in rows if row.get(key) is not None]
        ax.plot(xs, ys, marker="o", linewidth=2)
        for x, y, label in zip(xs, ys, labels):
            ax.annotate(label, (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
        ax.set_title(f"{title} ({direction})")
        ax.set_xlabel("optimizer step")
        ax.grid(True, alpha=0.25)
    for ax in axes[len(METRICS) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(plot_dir / "metric_convergence_curves.png")
    plt.close(fig)

    csv_path = plot_dir / "metric_convergence_points.csv"
    fields = ["label", "step", "metrics_json"] + [key for key, _, _ in METRICS]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write(",".join(fields) + "\n")
        for row in rows:
            values = []
            for field in fields:
                value = row.get(field, "")
                values.append(str(value))
            f.write(",".join(values) + "\n")
    (plot_dir / "metric_convergence_points.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def _eval_item(args, label: str, step: int, lora_path: Path):
    eval_dir = _resolve(args.output_root) / f"{args.run_name}_{label}_val{args.max_samples}"
    metrics_json = eval_dir / "metrics.json"
    expected = int(args.max_samples)
    if args.force_metrics and metrics_json.exists():
        metrics_json.unlink()
    if not metrics_json.exists():
        if _count_generated(eval_dir) < expected or not (eval_dir / "eval_index.jsonl").exists():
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
                    "false",
                ]
            )
        metric_cmd = [
            sys.executable,
            "scripts/eval_inpaint_outputs.py",
            "--eval_index",
            str((eval_dir / "eval_index.jsonl").relative_to(ROOT)),
            "--output_json",
            str(metrics_json.relative_to(ROOT)),
            "--device",
            args.device,
        ]
        if args.compute_lpips:
            metric_cmd.append("--compute_lpips")
        if args.compute_fid_kid:
            metric_cmd.append("--compute_fid_kid")
        if args.compute_cmmd:
            metric_cmd.append("--compute_cmmd")
        if args.lpips_net:
            metric_cmd.extend(["--lpips_net", args.lpips_net])
        if args.clip_model_name_or_path:
            metric_cmd.extend(["--clip_model_name_or_path", args.clip_model_name_or_path])
        if args.clip_batch_size is not None:
            metric_cmd.extend(["--clip_batch_size", args.clip_batch_size])
        _run(metric_cmd)
    row = {"label": label, "step": step, "metrics_json": str(metrics_json.relative_to(ROOT))}
    row.update(_load_means(metrics_json))
    return row


def main():
    p = argparse.ArgumentParser(description="Resumable LoRA checkpoint evaluation.")
    p.add_argument("--run_name", required=True)
    p.add_argument("--run_root", required=True)
    p.add_argument("--base_model", default="weights/base/stable-diffusion-inpainting")
    p.add_argument("--data_root", default="data_store/stage1/processed/stage1_building_mix")
    p.add_argument("--metadata_path", default="data_store/stage1/processed/stage1_building_mix/metadata_balanced2500.jsonl")
    p.add_argument("--output_root", default="results/evaluation")
    p.add_argument("--plot_dir", required=True)
    p.add_argument("--max_samples", type=int, default=300)
    p.add_argument("--split", default="val")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_inference_steps", type=int, default=30)
    p.add_argument("--guidance_scale", type=float, default=1.0)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--mixed_precision", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--prompt", default="aerial satellite image of buildings")
    p.add_argument("--stratify_field", default="dataset")
    p.add_argument("--device", default="cuda")
    p.add_argument("--include_final", action="store_true")
    p.add_argument("--force_metrics", action="store_true")
    p.add_argument("--compute_lpips", action="store_true")
    p.add_argument("--compute_fid_kid", action="store_true")
    p.add_argument("--compute_cmmd", action="store_true")
    p.add_argument("--lpips_net", default="alex", choices=["alex", "vgg", "squeeze"])
    p.add_argument("--clip_model_name_or_path", default=None)
    p.add_argument("--clip_batch_size", type=int, default=None)
    args = p.parse_args()

    run_root = _resolve(args.run_root)
    rows = []
    for step in _discover_steps(run_root):
        lora_path = run_root / "lora_checkpoints" / f"checkpoint-{step}" / "pytorch_lora_weights.safetensors"
        rows.append(_eval_item(args, str(step), step, lora_path))

    if args.include_final:
        final_path = run_root / "final" / "pytorch_lora_weights.safetensors"
        if final_path.exists():
            final_step = max([row["step"] for row in rows], default=0)
            rows.append(_eval_item(args, "final", final_step, final_path))

    rows.sort(key=lambda row: (row["step"], row["label"]))
    _plot(rows, _resolve(args.plot_dir))


if __name__ == "__main__":
    main()
