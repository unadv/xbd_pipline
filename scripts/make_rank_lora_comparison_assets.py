import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["spacenet2", "inria", "whu"]
COLUMNS = ["condition", "mask", "rank32", "rank64", "target"]
METRICS = [
    ("mask_psnr", "higher"),
    ("mask_ssim", "higher"),
    ("mask_l1", "lower"),
    ("mask_lpips", "lower"),
    ("crop_psnr", "higher"),
    ("crop_ssim", "higher"),
    ("crop_lpips", "lower"),
    ("crop_fid", "lower"),
    ("crop_kid_mean", "lower"),
    ("crop_cmmd", "lower"),
]


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def _read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _dataset(sample_id: str) -> str:
    text = sample_id.lower()
    if text.startswith("inria_"):
        return "inria"
    if text.startswith("spacenet2_"):
        return "spacenet2"
    if text.startswith("whu_"):
        return "whu"
    return "unknown"


def _select_evenly(rows, count: int):
    if len(rows) <= count:
        return rows
    if count <= 1:
        return [rows[0]]
    idxs = [round(i * (len(rows) - 1) / (count - 1)) for i in range(count)]
    return [rows[i] for i in idxs]


def _font(size: int, bold=False):
    names = ["arialbd.ttf" if bold else "arial.ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _open_square(path_text: str, size: int):
    image = Image.open(_resolve(path_text)).convert("RGB")
    image.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas


def _make_visual_sheets(rank32_index: Path, rank64_index: Path, output_dir: Path, samples_per_dataset: int, cell_width: int):
    rows32 = _read_jsonl(rank32_index)
    rows64 = {row["sample_id"]: row for row in _read_jsonl(rank64_index)}
    groups = {name: [] for name in DATASETS}
    for row32 in rows32:
        row64 = rows64.get(row32["sample_id"])
        if not row64:
            continue
        name = _dataset(row32["sample_id"])
        if name in groups:
            groups[name].append((row32, row64))

    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    title_font = _font(22, True)
    header_font = _font(15, True)
    for dataset in DATASETS:
        selected = _select_evenly(groups[dataset], samples_per_dataset)
        if not selected:
            continue
        title_h = 42
        header_h = 34
        gap = 8
        width = len(COLUMNS) * cell_width
        height = title_h + header_h + len(selected) * cell_width + max(0, len(selected) - 1) * gap
        canvas = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), f"{dataset.upper()} rank32 vs rank64 ({len(selected)} examples)", fill=(20, 24, 32), font=title_font)
        y = title_h
        for i, label in enumerate(COLUMNS):
            x = i * cell_width
            draw.rectangle((x, y, x + cell_width, y + header_h), fill=(236, 240, 245))
            draw.text((x + 8, y + 8), label, fill=(20, 24, 32), font=header_font)
        y += header_h
        for row32, row64 in selected:
            images = [
                _open_square(row32["condition_image"], cell_width),
                _open_square(row32["mask"], cell_width),
                _open_square(row32["generated_image"], cell_width),
                _open_square(row64["generated_image"], cell_width),
                _open_square(row32["target_image"], cell_width),
            ]
            for i, image in enumerate(images):
                canvas.paste(image, (i * cell_width, y))
            y += cell_width + gap
        out = output_dir / f"{dataset}_rank32_rank64_{samples_per_dataset}samples.png"
        canvas.save(out)
        written.append(out)
    return written


def _read_metric_csv(path: Path):
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            parsed = {"label": row["label"]}
            for key, value in row.items():
                if key in {"label", "metrics_json"}:
                    continue
                try:
                    parsed[key] = float(value) if value != "" else None
                except ValueError:
                    parsed[key] = value
            rows.append(parsed)
    return rows


def _plot_overlay(rank32_csv: Path, rank64_csv: Path, output_path: Path):
    r32 = _read_metric_csv(rank32_csv)
    r64 = _read_metric_csv(rank64_csv)
    def x(row):
        return 24000 if row["label"] == "final" else int(float(row["label"]))

    fig, axes = plt.subplots(5, 2, figsize=(13, 18), constrained_layout=True)
    for ax, (metric, trend) in zip(axes.ravel(), METRICS):
        rows32 = [row for row in r32 if isinstance(row.get(metric), (int, float))]
        rows64 = [row for row in r64 if isinstance(row.get(metric), (int, float))]
        ax.plot([x(row) for row in rows32], [row[metric] for row in rows32], marker="o", linewidth=1.8, label="rank32")
        ax.plot([x(row) for row in rows64], [row[metric] for row in rows64], marker="o", linewidth=1.8, label="rank64")
        ax.set_title(f"{metric} ({trend} better)")
        ax.set_xlabel("step")
        ax.grid(alpha=0.25)
        ax.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Build rank32 vs rank64 visual and metric comparison assets.")
    parser.add_argument("--rank32_index", required=True)
    parser.add_argument("--rank64_index", required=True)
    parser.add_argument("--rank32_csv", required=True)
    parser.add_argument("--rank64_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--samples_per_dataset", type=int, default=8)
    parser.add_argument("--cell_width", type=int, default=260)
    args = parser.parse_args()

    output_dir = _resolve(args.output_dir)
    visual_dir = output_dir / "visuals_checkpoint20000"
    written = _make_visual_sheets(
        _resolve(args.rank32_index),
        _resolve(args.rank64_index),
        visual_dir,
        args.samples_per_dataset,
        args.cell_width,
    )
    overlay = output_dir / "rank32_rank64_metric_overlay.png"
    _plot_overlay(_resolve(args.rank32_csv), _resolve(args.rank64_csv), overlay)
    manifest = {
        "visuals": [str(path.relative_to(ROOT)).replace("\\", "/") for path in written],
        "metric_overlay": str(overlay.relative_to(ROOT)).replace("\\", "/"),
        "samples_per_dataset": args.samples_per_dataset,
        "cell_width": args.cell_width,
    }
    (output_dir / "comparison_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for path in written:
        print(f"wrote {path.relative_to(ROOT)}")
    print(f"wrote {overlay.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
