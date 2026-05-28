import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from diffusers import StableDiffusionInpaintPipeline
from peft import LoraConfig
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl


def parse_args():
    p = argparse.ArgumentParser(description="Visualize a Stage2 LoRA accelerate checkpoint.")
    p.add_argument("--base_model", default="weights/base/stable-diffusion-inpainting")
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--metadata_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--samples_per_level", type=int, default=4)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--num_inference_steps", type=int, default=30)
    p.add_argument("--guidance_scale", type=float, default=1.0)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20260511)
    p.add_argument("--mixed_precision", choices=["fp16", "bf16", "fp32"], default="fp16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def _dtype(device: str, precision: str):
    if device != "cuda":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    return torch.float32


def _resolve(root: Path, path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else root / p


def _load_mask(mask_path: Path, size: int) -> Image.Image:
    mask = Image.open(mask_path).convert("L").resize((size, size), Image.NEAREST)
    arr = np.asarray(mask)
    return Image.fromarray(np.where(arr > 0, 255, 0).astype(np.uint8), mode="L")


def _masked_input(image: Image.Image, mask: Image.Image) -> Image.Image:
    x = np.asarray(image).copy()
    m = np.asarray(mask)
    x[m > 0] = 0
    return Image.fromarray(x)


def _label(img: Image.Image, text: str) -> Image.Image:
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, out.width, 24), fill=(0, 0, 0))
    draw.text((6, 5), text, fill=(255, 255, 255))
    return out


def _panel(cols: List[Image.Image], labels: List[str]) -> Image.Image:
    labeled = [_label(img, label) for img, label in zip(cols, labels)]
    w, h = labeled[0].size
    out = Image.new("RGB", (w * len(labeled), h))
    for i, img in enumerate(labeled):
        out.paste(img, (i * w, 0))
    return out


def _sample_rows(rows: List[Dict], per_level: int, seed: int) -> List[Dict]:
    rng = np.random.default_rng(seed)
    selected = []
    for level in ["minor", "major", "destroyed"]:
        pool = [r for r in rows if r.get("damage_level") == level]
        if not pool:
            continue
        idx = rng.choice(len(pool), size=min(per_level, len(pool)), replace=False)
        selected.extend(pool[int(i)] for i in idx)
    return selected


def _load_checkpoint_into_pipe(pipe, checkpoint_dir: Path, rank: int):
    cfg = LoraConfig(
        r=rank,
        lora_alpha=rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    pipe.unet.add_adapter(cfg)
    state_path = checkpoint_dir / "pytorch_model.bin"
    state = torch.load(state_path, map_location="cpu")
    missing, unexpected = pipe.unet.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if "lora_" in k]
    bad_unexpected = [k for k in unexpected if "lora_" in k]
    if bad_missing or bad_unexpected:
        raise RuntimeError(f"LoRA key mismatch: missing={bad_missing[:5]} unexpected={bad_unexpected[:5]}")


def main():
    args = parse_args()
    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.output_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"output_dir exists and is non-empty: {out_dir}; pass --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dtype = _dtype(device, args.mixed_precision)

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        safety_checker=None,
    )
    _load_checkpoint_into_pipe(pipe, Path(args.checkpoint_dir), args.rank)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    rows = _sample_rows(read_jsonl(args.metadata_path), args.samples_per_level, args.seed)
    manifest = []
    for i, row in enumerate(rows):
        pre = Image.open(_resolve(data_root, row["condition_image"])).convert("RGB").resize(
            (args.resolution, args.resolution), Image.LANCZOS
        )
        target = Image.open(_resolve(data_root, row["target_image"])).convert("RGB").resize(
            (args.resolution, args.resolution), Image.LANCZOS
        )
        mask = _load_mask(_resolve(data_root, row["mask"]), args.resolution)
        masked = _masked_input(pre, mask)

        generator = torch.Generator(device=device).manual_seed(args.seed + i)
        result = pipe(
            prompt=row.get("prompt", ""),
            image=masked,
            mask_image=mask,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.num_inference_steps,
            strength=args.strength,
            generator=generator,
        ).images[0]
        composite = Image.composite(result, pre, mask)

        stem = f"{i:02d}_{row.get('damage_level', 'unknown')}_{Path(row['target_image']).stem}"
        panel = _panel(
            [pre, mask.convert("RGB"), masked, composite, target],
            ["pre", "mask", "masked", "generated", "target"],
        )
        panel_path = out_dir / f"{stem}_panel.png"
        gen_path = out_dir / f"{stem}_generated.png"
        panel.save(panel_path)
        composite.save(gen_path)
        manifest.append({**row, "panel": str(panel_path), "generated": str(gen_path)})

    write_jsonl(str(out_dir / "manifest.jsonl"), manifest)
    print(f"wrote {len(manifest)} panels to {out_dir}")


if __name__ == "__main__":
    main()
