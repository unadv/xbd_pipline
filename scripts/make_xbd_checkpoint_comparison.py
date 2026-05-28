import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionInpaintPipeline, UNet2DConditionModel
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def select_evenly(rows, count):
    if len(rows) <= count:
        return rows
    idxs = [round(i * (len(rows) - 1) / (count - 1)) for i in range(count)]
    return [rows[i] for i in idxs]


def mask_image(mask_path: Path, size: int):
    mask = Image.open(mask_path).convert("L").resize((size, size), Image.NEAREST)
    arr = np.asarray(mask)
    return Image.fromarray(np.where(arr > 0, 255, 0).astype(np.uint8), "L")


def masked_input(condition: Image.Image, mask: Image.Image):
    rgb = np.asarray(condition).copy()
    m = np.asarray(mask)
    rgb[m > 0] = 0
    return Image.fromarray(rgb)


def load_unet_from_state(base_model: Path, state_dir: Path, dtype):
    unet = UNet2DConditionModel.from_pretrained(str(base_model), subfolder="unet", torch_dtype=dtype)
    state = torch.load(str(state_dir / "pytorch_model.bin"), map_location="cpu")
    unet.load_state_dict(state, strict=True)
    return unet


def labeled(img: Image.Image, label: str, width: int, label_h: int = 28):
    img = img.convert("RGB").resize((width, width), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, width + label_h), "white")
    canvas.paste(img, (0, label_h))
    ImageDraw.Draw(canvas).text((4, 5), label[:80], fill=(0, 0, 0))
    return canvas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_index", default="results/evaluation/xbd_empty_prompt_full_unet_1000_hold300/eval_index.jsonl")
    p.add_argument("--base_model", default="weights/base/stable-diffusion-inpainting")
    p.add_argument("--spacenet_checkpoint", default="output/stage2/pretrain/spacenet2_full_unet_pretrain_3000steps/checkpoints/checkpoint-7000")
    p.add_argument("--output_dir", default="results/evaluation/xbd_checkpoint_comparison_hold300")
    p.add_argument("--asset_dir", default="docs/assets/xbd_empty_prompt_finetune")
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--num_inference_steps", type=int, default=20)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    rows = select_evenly(load_jsonl(ROOT / args.eval_index), args.count)
    out_dir = ROOT / args.output_dir
    gen_dir = out_dir / "spacenet7000_generated"
    panel_dir = out_dir / "comparison_panels"
    gen_dir.mkdir(parents=True, exist_ok=True)
    panel_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    base_model = ROOT / args.base_model
    pipe = StableDiffusionInpaintPipeline.from_pretrained(str(base_model), torch_dtype=dtype, safety_checker=None)
    pipe.unet = load_unet_from_state(base_model, ROOT / args.spacenet_checkpoint, dtype)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    generated_rows = []
    for i, row in enumerate(rows):
        sample_id = row["sample_id"]
        seed = int(row["seed"])
        condition = Image.open(ROOT / row["condition_image"]).convert("RGB").resize((args.resolution, args.resolution), Image.Resampling.LANCZOS)
        target = Image.open(ROOT / row["target_image"]).convert("RGB").resize((args.resolution, args.resolution), Image.Resampling.LANCZOS)
        mask = mask_image(ROOT / row["mask"], args.resolution)
        masked = masked_input(condition, mask)
        gen_path = gen_dir / f"{sample_id}_seed{seed}.png"
        if gen_path.exists():
            spacenet = Image.open(gen_path).convert("RGB")
        else:
            generator = torch.Generator(device=device).manual_seed(seed)
            raw = pipe(
                prompt="",
                image=masked,
                mask_image=mask,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.num_inference_steps,
                strength=args.strength,
                generator=generator,
            ).images[0]
            spacenet = Image.composite(raw, condition, mask)
            spacenet.save(gen_path)

        xbd1000 = Image.open(ROOT / row["generated_image"]).convert("RGB")
        xbd8000 = Image.open(ROOT / row["generated_image"].replace("_1000_", "_8000_")).convert("RGB")
        xbd10000 = Image.open(ROOT / row["generated_image"].replace("_1000_", "_10000_")).convert("RGB")

        cols = [
            labeled(condition, "condition", 256),
            labeled(mask.convert("RGB"), f"mask {row.get('damage_level')}", 256),
            labeled(masked, "masked input", 256),
            labeled(spacenet, "SpaceNet2-7000", 256),
            labeled(xbd1000, "xBD-1000", 256),
            labeled(xbd8000, "xBD-8000", 256),
            labeled(xbd10000, "xBD-10000", 256),
            labeled(target, "target", 256),
        ]
        panel = Image.new("RGB", (sum(c.width for c in cols), cols[0].height), "white")
        x = 0
        for col in cols:
            panel.paste(col, (x, 0))
            x += col.width
        panel_path = panel_dir / f"{sample_id}_seed{seed}_comparison.png"
        panel.save(panel_path)
        generated_rows.append({"sample_id": sample_id, "seed": seed, "panel": str(panel_path.relative_to(ROOT))})

    asset_dir = ROOT / args.asset_dir
    asset_dir.mkdir(parents=True, exist_ok=True)
    pad = 16
    for group in range(5):
        paths = [ROOT / r["panel"] for r in generated_rows[group * 4 : (group + 1) * 4]]
        thumbs = [Image.open(path).convert("RGB") for path in paths]
        cell_w = max(t.width for t in thumbs)
        cell_h = max(t.height for t in thumbs)
        sheet = Image.new("RGB", (cell_w + pad * 2, cell_h * len(thumbs) + pad * (len(thumbs) + 1)), (245, 245, 245))
        for i, thumb in enumerate(thumbs):
            sheet.paste(thumb, (pad, pad + i * (cell_h + pad)))
        out = asset_dir / f"comparison_spacenet_xbd_group{group+1}.png"
        sheet.save(out)
        print(out)

    (out_dir / "comparison_index.json").write_text(json.dumps(generated_rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
