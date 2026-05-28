import argparse
import os
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionInpaintPipeline, UNet2DConditionModel
from PIL import Image


def str2bool(v):
    if isinstance(v, bool):
        return v
    x = str(v).lower()
    if x in {"1", "true", "yes", "y"}:
        return True
    if x in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid bool: {v}")


def parse_args():
    p = argparse.ArgumentParser(description="Stage2 inpainting inference")
    p.add_argument("--base_model", type=str, required=True)
    p.add_argument("--stage2_lora_path", type=str, default=None)
    p.add_argument("--stage2_full_unet_path", type=str, default=None)
    p.add_argument("--test_image", type=str, default=None)
    p.add_argument("--test_mask", type=str, default=None)
    p.add_argument("--test_root", type=str, default="data_store/stage2/test")
    p.add_argument("--image_list", type=str, default=None)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--prompt", type=str, default="high-resolution satellite image of urban buildings, rooftop structures, top-down nadir view, realistic texture")
    p.add_argument("--panel_only", type=str2bool, default=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--mixed_precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    return p.parse_args()


def _dtype(device: str, precision: str):
    if device != "cuda":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    return torch.float32


def load_mask_binary(mask_path: str, size: int):
    mask = Image.open(mask_path).convert("L").resize((size, size), Image.NEAREST)
    mask_np = np.array(mask)
    mask_bin_np = np.where(mask_np > 0, 255, 0).astype(np.uint8)
    return Image.fromarray(mask_bin_np, mode="L")


def build_masked_input(init_image: Image.Image, mask_bin: Image.Image):
    x = np.array(init_image)
    m = np.array(mask_bin)
    y = x.copy()
    y[m > 0] = 0
    return Image.fromarray(y)


def build_panel(init_image: Image.Image, mask_bin: Image.Image, masked_input: Image.Image, output: Image.Image):
    h = init_image.height
    w = init_image.width
    panel = Image.new("RGB", (w * 4, h))
    panel.paste(init_image.convert("RGB"), (0, 0))
    panel.paste(mask_bin.convert("RGB"), (w, 0))
    panel.paste(masked_input.convert("RGB"), (w * 2, 0))
    panel.paste(output.convert("RGB"), (w * 3, 0))
    return panel


def resolve_mask_path(mask_dir: Path, image_stem: str):
    candidates = [
        mask_dir / f"{image_stem}_rgb.png",
        mask_dir / f"{image_stem}.png",
        mask_dir / f"{image_stem.replace('_post_disaster', '_pre_disaster')}.png",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"mask not found for image stem: {image_stem}")


def collect_pairs(args):
    if args.image_list is None:
        if args.test_image is None or args.test_mask is None:
            raise ValueError("single mode requires --test_image and --test_mask")
        return [(Path(args.test_image), Path(args.test_mask))]
    test_root = Path(args.test_root)
    image_dir = test_root / "images"
    mask_dir = test_root / "masks"
    pairs = []
    with open(args.image_list, "r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if not name:
                continue
            image_path = Path(name)
            if not image_path.is_absolute():
                image_path = image_dir / name
            if not image_path.exists():
                raise FileNotFoundError(f"image missing: {image_path}")
            mask_path = resolve_mask_path(mask_dir, image_path.stem)
            pairs.append((image_path, mask_path))
    return pairs


def run_single(pipe, image_path: Path, mask_path: Path, args, device: str, seed_offset: int):
    init_image = Image.open(image_path).convert("RGB").resize((args.resolution, args.resolution), Image.LANCZOS)
    mask_bin = load_mask_binary(str(mask_path), args.resolution)
    masked_input = build_masked_input(init_image, mask_bin)
    generator = torch.Generator(device=device).manual_seed(args.seed + seed_offset)
    raw_output = pipe(
        prompt=args.prompt,
        image=masked_input,
        mask_image=mask_bin,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.num_inference_steps,
        strength=args.strength,
        generator=generator,
    ).images[0]
    final_image = Image.composite(raw_output, init_image, mask_bin)
    stem = image_path.stem
    if not args.panel_only:
        final_image.save(str(Path(args.output_dir) / f"{stem}_result.png"))
    panel = build_panel(init_image, mask_bin, masked_input, final_image)
    panel.save(str(Path(args.output_dir) / f"{stem}_panel.png"))


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = _dtype(device, args.mixed_precision)
    pipe = StableDiffusionInpaintPipeline.from_pretrained(args.base_model, torch_dtype=dtype, safety_checker=None)
    if args.stage2_full_unet_path:
        pipe.unet = UNet2DConditionModel.from_pretrained(args.stage2_full_unet_path, torch_dtype=dtype)
    if args.stage2_lora_path:
        pipe.load_lora_weights(args.stage2_lora_path)
    pipe.to(device)
    pairs = collect_pairs(args)
    for i, (image_path, mask_path) in enumerate(pairs):
        run_single(pipe, image_path, mask_path, args, device, i)


if __name__ == "__main__":
    main()

