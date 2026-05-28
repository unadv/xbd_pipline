import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["condition", "mask", "masked input", "generated", "target"]


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return ROOT / path


def _dataset(sample_id: str) -> str:
    text = sample_id.lower()
    if text.startswith("inria_"):
        return "inria"
    if text.startswith("spacenet2_"):
        return "spacenet2"
    if text.startswith("whu_"):
        return "whu"
    return "unknown"


def _font(size: int, bold: bool = False):
    names = ["arialbd.ttf" if bold else "arial.ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _read_rows(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _select_evenly(rows, count: int):
    if len(rows) <= count:
        return rows
    if count <= 1:
        return [rows[0]]
    idxs = [round(i * (len(rows) - 1) / (count - 1)) for i in range(count)]
    return [rows[i] for i in idxs]


def _split_panel(panel: Image.Image):
    width, height = panel.size
    cell_w = width // 5
    return [panel.crop((i * cell_w, 0, (i + 1) * cell_w, height)) for i in range(5)]


def _make_sheet(dataset: str, rows, output_path: Path, cell_width: int):
    title_h = 42
    header_h = 34
    gap = 8
    cell_h = cell_width
    width = cell_width * 5
    height = title_h + header_h + len(rows) * cell_h + max(0, len(rows) - 1) * gap
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = _font(22, bold=True)
    header_font = _font(15, bold=True)

    draw.text((10, 8), f"{dataset.upper()} final val samples ({len(rows)} examples)", fill=(20, 24, 32), font=title_font)
    y = title_h
    for i, label in enumerate(COLUMNS):
        x = i * cell_width
        draw.rectangle((x, y, x + cell_width, y + header_h), fill=(236, 240, 245))
        draw.text((x + 8, y + 8), label, fill=(20, 24, 32), font=header_font)

    y += header_h
    for row in rows:
        panel = Image.open(_resolve(row["panel"])).convert("RGB")
        for i, crop in enumerate(_split_panel(panel)):
            crop.thumbnail((cell_width, cell_h), Image.LANCZOS)
            x = i * cell_width + (cell_width - crop.width) // 2
            canvas.paste(crop, (x, y))
        y += cell_h + gap

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def main():
    p = argparse.ArgumentParser(description="Make readable dataset-wise contact sheets for Stage1 LoRA final eval panels.")
    p.add_argument("--eval_index", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--samples_per_dataset", type=int, default=8)
    p.add_argument("--cell_width", type=int, default=220)
    args = p.parse_args()

    rows = _read_rows(_resolve(args.eval_index))
    groups = {}
    for row in rows:
        groups.setdefault(_dataset(row.get("sample_id", "")), []).append(row)

    output_dir = _resolve(args.output_dir)
    written = []
    for name in ["spacenet2", "inria", "whu"]:
        selected = _select_evenly(groups.get(name, []), args.samples_per_dataset)
        if not selected:
            continue
        out = output_dir / f"{name}_{args.samples_per_dataset}samples_contact_sheet.png"
        _make_sheet(name, selected, out, args.cell_width)
        written.append(out)

    manifest = {
        "eval_index": str(_resolve(args.eval_index).relative_to(ROOT)),
        "samples_per_dataset": args.samples_per_dataset,
        "cell_width": args.cell_width,
        "outputs": [str(path.relative_to(ROOT)) for path in written],
    }
    (output_dir / "contact_sheets_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for path in written:
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
