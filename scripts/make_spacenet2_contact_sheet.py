import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def parse_args():
    p = argparse.ArgumentParser(description="Build a SpaceNet2 contact sheet from evaluation panels.")
    p.add_argument("--panel_dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--thumb_width", type=int, default=520)
    p.add_argument("--drop_target_col", action="store_true")
    return p.parse_args()


def select_evenly(files, count):
    if len(files) <= count:
        return files
    if count <= 1:
        return [files[0]]
    idxs = [round(i * (len(files) - 1) / (count - 1)) for i in range(count)]
    return [files[i] for i in idxs]


def drop_last_panel_col(img):
    w, h = img.size
    col_w = w // 5
    if col_w <= 0 or w % 5 != 0:
        return img
    return img.crop((0, 0, col_w * 4, h))


def add_label(img, text, label_h=28):
    canvas = Image.new("RGB", (img.width, img.height + label_h), "white")
    canvas.paste(img, (0, label_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 5), text[:90], fill=(0, 0, 0))
    return canvas


def main():
    args = parse_args()
    panel_dir = Path(args.panel_dir)
    files = sorted(panel_dir.glob("*_panel.png"))
    if not files:
        raise FileNotFoundError(f"no *_panel.png under {panel_dir}")
    selected = select_evenly(files, args.count)

    thumbs = []
    for path in selected:
        img = Image.open(path).convert("RGB")
        if args.drop_target_col:
            img = drop_last_panel_col(img)
        scale = args.thumb_width / img.width
        thumb_h = max(1, int(img.height * scale))
        img = img.resize((args.thumb_width, thumb_h), Image.Resampling.LANCZOS)
        thumbs.append(add_label(img, path.name))

    cols = max(1, args.cols)
    rows = (len(thumbs) + cols - 1) // cols
    pad = 16
    cell_w = max(t.width for t in thumbs)
    cell_h = max(t.height for t in thumbs)
    out = Image.new("RGB", (cols * cell_w + (cols + 1) * pad, rows * cell_h + (rows + 1) * pad), (245, 245, 245))
    for i, thumb in enumerate(thumbs):
        r, c = divmod(i, cols)
        out.paste(thumb, (pad + c * (cell_w + pad), pad + r * (cell_h + pad)))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.save(output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
