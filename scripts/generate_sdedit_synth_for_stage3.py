"""
SDEdit diagnostic: generate synthetic post-disaster images from real xBD pre images
using img2img (noise + denoise). No mask, no hard composite.

Diagnostic purpose: test whether removing hard composite boundary artifacts
improves ChangeOS few-shot performance vs. the two-step inpainting pipeline.

Usage:
  python scripts/generate_sdedit_synth_for_stage3.py \
    --input_manifest data_store/full/stage3/<variant>/manifests/5pct/seed_42/train_real.jsonl \
    --output_root data_store/full/stage3/<variant>/synthetic_sdedit \
    --synth_seed 1001 \
    --strength 0.6
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl


def _resolve(path_str: str, project_root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else project_root / p


def _to_rel(path: Path, project_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root.resolve()))
    except ValueError:
        return str(path.resolve())


def _load_existing(path: Path):
    if not path.exists():
        return []
    return read_jsonl(str(path))


def _merge(existing, new_rows):
    merged = {}
    for row in existing + new_rows:
        key = (row.get("sample_id"), str(row.get("synth_seed")), row.get("synthetic_mode"))
        merged[key] = row
    return list(merged.values())


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_manifest", required=True,
                   help="Real train manifest from build_stage3_manifests.py build-real "
                        "(must have source_type=real, split=train, fewshot_level set)")
    p.add_argument("--project_root", default=str(ROOT))
    p.add_argument("--base_model", default="weights/base/stable-diffusion-v1-5",
                   help="SD1.5 base model path (img2img, NOT inpainting)")
    p.add_argument("--output_root", required=True,
                   help="Root directory for synthetic outputs and synthetic_index.jsonl")
    p.add_argument("--synth_seed", type=int, default=1001)
    p.add_argument("--strength", type=float, default=0.6,
                   help="SDEdit noise strength [0,1]. Higher = more change, less structure preserved")
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--num_inference_steps", type=int, default=30)
    p.add_argument("--resolution", type=int, default=512,
                   help="SD inference resolution (SD1.5 native: 512)")
    p.add_argument("--output_resolution", type=int, default=1024,
                   help="Final saved resolution; output is upsampled to this after SD inference")
    p.add_argument("--damage_prompt", default=(
        "high-resolution satellite image of destroyed urban buildings, "
        "rubble, collapsed roofs, debris, top-down nadir view, disaster damage"
    ))
    p.add_argument("--negative_prompt", default=(
        "blurry, low quality, cartoon, painting, distorted"
    ))
    p.add_argument("--device", default="auto")
    p.add_argument("--mixed_precision", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--limit", type=int, default=None, help="Debug: only process first N rows")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()

    try:
        import torch
        from diffusers import StableDiffusionImg2ImgPipeline
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Missing dependency: {exc}") from exc

    rows = [r for r in read_jsonl(args.input_manifest)
            if r.get("source_type") == "real" and r.get("split") == "train"]
    if not rows:
        raise RuntimeError("No real train rows found in manifest")
    if args.limit:
        rows = rows[:args.limit]
    print(f"Input rows: {len(rows)}")

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    dtype = dtype_map[args.mixed_precision] if device == "cuda" else torch.float32

    base_model = _resolve(args.base_model, project_root)
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        str(base_model), torch_dtype=dtype, safety_checker=None
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    print(f"Loaded img2img pipeline from {base_model} on {device}")

    out_root = Path(args.output_root).resolve()
    img_dir = out_root / f"sdedit_seed_{args.synth_seed}" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    generated = []
    for idx, row in enumerate(rows, 1):
        sample_id = row["sample_id"]

        # Output path for synthetic post image
        post_stem = sample_id  # already ends with _post_disaster
        post_out = img_dir / f"{post_stem}.png"

        if not args.overwrite and post_out.exists():
            pass
        else:
            pre_path = _resolve(row["pre_image"], project_root)
            pre_img = Image.open(pre_path).convert("RGB").resize(
                (args.resolution, args.resolution), Image.LANCZOS
            )

            generator = torch.Generator(device=device).manual_seed(args.synth_seed + idx)
            result = pipe(
                prompt=args.damage_prompt,
                negative_prompt=args.negative_prompt,
                image=pre_img,
                strength=args.strength,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.num_inference_steps,
                generator=generator,
            )
            synth_post = result.images[0]
            if args.output_resolution != args.resolution:
                synth_post = synth_post.resize(
                    (args.output_resolution, args.output_resolution), Image.LANCZOS
                )
            synth_post.save(post_out)

        generated.append({
            "sample_id": sample_id,
            "pre_image": row["pre_image"],          # reuse real pre image path
            "post_image": _to_rel(post_out, project_root),
            "label_mask": row["label_mask"],         # reuse real xBD damage mask
            "split": "train",
            "source_type": "synthetic",
            "event_id": row.get("event_id", sample_id.split("_")[0]),
            "fewshot_level": row.get("fewshot_level", "full"),
            "synth_seed": args.synth_seed,
            "stage2_route": "sdedit",
            "synthetic_mode": "sdedit",
            "sdedit_strength": args.strength,
        })

        if idx % 20 == 0 or idx == len(rows):
            print(f"  {idx}/{len(rows)}")

    index_path = out_root / "synthetic_index.jsonl"
    existing = _load_existing(index_path)
    merged = _merge(existing, generated)
    write_jsonl(str(index_path), merged)
    print(f"Done. synthetic_index: {index_path} ({len(merged)} rows)")


if __name__ == "__main__":
    main()
