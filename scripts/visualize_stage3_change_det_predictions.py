import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stages.stage3_change_det.dataset import Stage3ChangeDataset
from stages.stage3_change_det.model import TinyChangeUNet


def _to_uint8_rgb(tensor: torch.Tensor) -> Image.Image:
    arr = ((tensor[:3].detach().cpu().clamp(-1, 1) + 1.0) * 127.5).byte()
    arr = arr.permute(1, 2, 0).numpy()
    return Image.fromarray(arr, mode="RGB")


def _mask_image(mask: torch.Tensor, color):
    m = mask.detach().cpu().squeeze(0).numpy() > 0.5
    img = Image.new("RGB", (m.shape[1], m.shape[0]), (20, 20, 20))
    pix = img.load()
    for y in range(m.shape[0]):
        for x in range(m.shape[1]):
            if m[y, x]:
                pix[x, y] = color
    return img


def _error_overlay(gt: torch.Tensor, pred: torch.Tensor) -> Image.Image:
    g = gt.detach().cpu().squeeze(0).numpy() > 0.5
    p = pred.detach().cpu().squeeze(0).numpy() > 0.5
    h, w = g.shape
    img = Image.new("RGB", (w, h), (25, 25, 25))
    pix = img.load()
    for y in range(h):
        for x in range(w):
            if g[y, x] and p[y, x]:
                pix[x, y] = (255, 210, 40)  # TP
            elif (not g[y, x]) and p[y, x]:
                pix[x, y] = (240, 70, 70)  # FP
            elif g[y, x] and (not p[y, x]):
                pix[x, y] = (70, 140, 255)  # FN
    return img


def _label(img: Image.Image, text: str, font) -> Image.Image:
    pad = 28
    out = Image.new("RGB", (img.width, img.height + pad), (255, 255, 255))
    out.paste(img, (0, pad))
    draw = ImageDraw.Draw(out)
    draw.text((6, 6), text, fill=(20, 20, 20), font=font)
    return out


def _sample_metrics(gt: torch.Tensor, pred: torch.Tensor):
    g = gt >= 0.5
    p = pred >= 0.5
    tp = int((g & p).sum().item())
    fp = int((~g & p).sum().item())
    fn = int((g & ~p).sum().item())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def parse_args():
    p = argparse.ArgumentParser(description="Visualize Stage3 change-det predictions.")
    p.add_argument("--manifest_path", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--project_root", default=str(ROOT))
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--num_samples", type=int, default=12)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--damage_only", action="store_true")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if args.device == "auto" and not torch.cuda.is_available():
        device = torch.device("cpu")

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    base_channels = int(ckpt.get("args", {}).get("base_channels", 32))
    model = TinyChangeUNet(in_channels=6, base_channels=base_channels)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()

    ds = Stage3ChangeDataset(
        manifest_path=args.manifest_path,
        image_size=args.image_size,
        augment=False,
        project_root=args.project_root,
    )
    rows = ds.samples
    indices = list(range(len(rows)))
    if args.damage_only:
        damage_indices = [i for i, row in enumerate(rows) if int(row.get("damage_pixels") or 0) > 0]
        indices = damage_indices or indices
    indices = indices[: args.num_samples]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    sample_summaries = []
    row_images = []

    with torch.no_grad():
        for order, idx in enumerate(indices, start=1):
            item = ds[idx]
            x = item["input_tensor"].unsqueeze(0).to(device)
            logits = model(x)
            pred = (torch.sigmoid(logits)[0].cpu() >= args.threshold).float()
            gt = item["target_mask"].cpu()
            precision, recall, f1 = _sample_metrics(gt, pred)

            pre = _to_uint8_rgb(item["input_tensor"][:3])
            post = _to_uint8_rgb(item["input_tensor"][3:])
            gt_img = _mask_image(gt, (40, 210, 90))
            pred_img = _mask_image(pred, (240, 70, 70))
            err_img = _error_overlay(gt, pred)

            panels = [
                _label(pre, "pre", font),
                _label(post, "post", font),
                _label(gt_img, "GT damage", font),
                _label(pred_img, "pred damage", font),
                _label(err_img, f"TP yellow / FP red / FN blue | F1 {f1:.3f}", font),
            ]
            sheet = Image.new("RGB", (sum(p.width for p in panels), max(p.height for p in panels)), (255, 255, 255))
            x0 = 0
            for panel in panels:
                sheet.paste(panel, (x0, 0))
                x0 += panel.width

            sample_id = item["sample_id"]
            safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in sample_id)
            sample_path = out_dir / f"{order:02d}_{safe_id}.png"
            sheet.save(sample_path)
            row_images.append(sheet)
            sample_summaries.append(
                {
                    "sample_id": sample_id,
                    "path": str(sample_path),
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "damage_pixels": rows[idx].get("damage_pixels"),
                }
            )

    if row_images:
        contact = Image.new(
            "RGB",
            (max(img.width for img in row_images), sum(img.height for img in row_images)),
            (255, 255, 255),
        )
        y0 = 0
        for img in row_images:
            contact.paste(img, (0, y0))
            y0 += img.height
        contact.save(out_dir / "contact_sheet.png")

    with (out_dir / "visual_summary.json").open("w", encoding="utf-8") as f:
        json.dump(sample_summaries, f, indent=2, ensure_ascii=False)
    print(json.dumps({"output_dir": str(out_dir), "num_samples": len(sample_summaries)}, indent=2))


if __name__ == "__main__":
    main()
