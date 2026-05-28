import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


METRICS = [
    ("mask_psnr", "Mask PSNR", "higher"),
    ("mask_ssim", "Mask SSIM", "higher"),
    ("mask_lpips", "Mask LPIPS", "lower"),
    ("crop_lpips", "Crop LPIPS", "lower"),
    ("crop_fid", "Crop FID", "lower"),
    ("crop_cmmd", "Crop CMMD", "lower"),
]


def load_metrics(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = payload.get("summary", {})
    dist = payload.get("distribution_metrics", {})
    out = {}
    for key, value in summary.items():
        if isinstance(value, dict) and "mean" in value:
            out[key] = value["mean"]
    crop_dist = dist.get("crop", {})
    if crop_dist.get("status") == "ok":
        out["crop_fid"] = crop_dist.get("fid")
        out["crop_kid_mean"] = crop_dist.get("kid_mean")
    crop_cmmd = dist.get("cmmd_crop", {})
    if crop_cmmd.get("status") == "ok":
        out["crop_cmmd"] = crop_cmmd.get("cmmd")
    return out


def main():
    parser = argparse.ArgumentParser(description="Plot SpaceNet2 val24 convergence curves.")
    parser.add_argument("--output_dir", default="results/evaluation/spacenet2_convergence_val24")
    parser.add_argument(
        "--run",
        action="append",
        nargs=3,
        metavar=("LABEL", "STEP", "METRICS_JSON"),
        required=True,
        help="Run label, numeric step, and metrics.json path. Use step 0 for base.",
    )
    args = parser.parse_args()

    output_dir = (ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for label, step_text, metrics_path in args.run:
        path = Path(metrics_path)
        if not path.is_absolute():
            path = ROOT / path
        row = {"label": label, "step": int(step_text), "metrics_json": str(path.relative_to(ROOT))}
        row.update(load_metrics(path))
        rows.append(row)
    rows.sort(key=lambda x: x["step"])

    (output_dir / "convergence_points.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), dpi=160)
    axes = axes.reshape(-1)
    for ax, (key, title, direction) in zip(axes, METRICS):
        xs = [row["step"] for row in rows if row.get(key) is not None]
        ys = [row[key] for row in rows if row.get(key) is not None]
        labels = [row["label"] for row in rows if row.get(key) is not None]
        ax.plot(xs, ys, marker="o", linewidth=2)
        for x, y, label in zip(xs, ys, labels):
            ax.annotate(label, (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7)
        ax.set_title(f"{title} ({direction})")
        ax.set_xlabel("optimizer step")
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "convergence_curves.png")
    print(f"wrote {output_dir / 'convergence_curves.png'}")
    print(f"wrote {output_dir / 'convergence_points.json'}")


if __name__ == "__main__":
    main()
