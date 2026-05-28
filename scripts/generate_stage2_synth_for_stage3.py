import argparse
import hashlib
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl


def _parse_int_list(text: str) -> List[int]:
    out = []
    for token in text.split(","):
        token = token.strip()
        if token:
            out.append(int(token))
    if not out:
        raise ValueError("empty integer list")
    return out


def _resolve_path(path_str: str, project_root: Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return project_root / p


def _to_project_relative(path: Path, project_root: Path) -> str:
    rp = path.resolve()
    try:
        return str(rp.relative_to(project_root.resolve()))
    except ValueError:
        return str(rp)


def _stable_offset(sample_id: str) -> int:
    digest = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _mask_binary(mask_path: Path, size: int) -> Image.Image:
    mask = Image.open(mask_path).convert("L").resize((size, size), Image.NEAREST)
    pix = [255 if v > 0 else 0 for v in mask.getdata()]
    out = Image.new("L", mask.size)
    out.putdata(pix)
    return out


def _masked_input(init_image: Image.Image, mask_bin: Image.Image) -> Image.Image:
    rgb = list(init_image.getdata())
    m = list(mask_bin.getdata())
    out = []
    for px, mv in zip(rgb, m):
        out.append((0, 0, 0) if mv > 0 else px)
    image = Image.new("RGB", init_image.size)
    image.putdata(out)
    return image


def _composite(fg: Image.Image, bg: Image.Image, mask_bin: Image.Image,
               blend_mode: str, blend_sigma: float) -> Image.Image:
    if blend_mode == "hard":
        return Image.composite(fg, bg, mask_bin)
    if blend_mode == "none":
        return fg
    m = np.array(mask_bin).astype(np.float32) / 255.0
    if blend_sigma > 0:
        m = gaussian_filter(m, sigma=blend_sigma)
        m = np.clip(m, 0.0, 1.0)
    fg_arr = np.array(fg).astype(np.float32)
    bg_arr = np.array(bg).astype(np.float32)
    blended = (fg_arr * m[:, :, None] + bg_arr * (1 - m[:, :, None])).astype(np.uint8)
    return Image.fromarray(blended)


def _load_stage2_metadata_map(metadata_path: Path) -> Dict[str, Dict]:
    rows = read_jsonl(str(metadata_path))
    out = {}
    for row in rows:
        sample_id = Path(row["target_image"]).stem
        out[sample_id] = row
    return out


def _load_existing_index(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    return read_jsonl(str(path))


def _merge_index(existing: List[Dict], new_rows: List[Dict]) -> List[Dict]:
    merged = {}
    for row in existing + new_rows:
        key = (
            row.get("sample_id"),
            str(row.get("synth_seed")),
            row.get("stage2_route"),
            row.get("post_image"),
        )
        merged[key] = row
    return list(merged.values())


def parse_args():
    p = argparse.ArgumentParser(description="Generate Stage2 synthetic post images for Stage3")
    p.add_argument("--input_manifest", type=str, required=True)
    p.add_argument("--stage2_train_metadata", type=str, default="data_store/full/stage2/train/metadata.jsonl")
    p.add_argument("--stage2_train_root", type=str, default="data_store/full/stage2/train")
    p.add_argument("--base_model", type=str, default="weights/base/stable-diffusion-inpainting")
    p.add_argument(
        "--stage2_full_unet_path",
        type=str,
        default="output/stage2/full_4000/stage2-inpaint-stage1-full-to-full/final/unet",
    )
    p.add_argument("--stage2_lora_path", type=str, default=None)
    p.add_argument("--output_root", type=str, default="data_store/full/stage3/synthetic")
    p.add_argument("--stage2_route", type=str, default="stage1_full->full")
    p.add_argument("--synth_seeds", type=str, default="1001,1002,1003")
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--blend_mode", type=str, default="soft", choices=["hard", "soft", "none"],
                   help="hard: binary mask composite (old default); soft: Gaussian-blurred mask; none: raw SD output")
    p.add_argument("--blend_sigma", type=float, default=15.0,
                   help="Gaussian sigma for soft blend in pixels (at output resolution)")
    p.add_argument("--mixed_precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--project_root", type=str, default=str(ROOT))
    return p.parse_args()


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "torch is required for synthetic generation. "
            "Please install the project environment first."
        ) from exc

    synth_seeds = _parse_int_list(args.synth_seeds)
    input_rows = read_jsonl(args.input_manifest)

    rows = [r for r in input_rows if r.get("source_type") == "real" and r.get("split") == "train"]
    dedup = {}
    for row in rows:
        dedup[row["sample_id"]] = row
    rows = list(dedup.values())
    rows = sorted(rows, key=lambda x: x["sample_id"])
    if args.limit is not None:
        rows = rows[: args.limit]

    if not rows:
        raise RuntimeError("input manifest has no train real rows")

    stage2_meta_map = _load_stage2_metadata_map(Path(args.stage2_train_metadata).resolve())
    stage2_train_root = Path(args.stage2_train_root).resolve()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    dtype = torch.float32
    if device == "cuda":
        if args.mixed_precision == "fp16":
            dtype = torch.float16
        elif args.mixed_precision == "bf16":
            dtype = torch.bfloat16

    from diffusers import StableDiffusionInpaintPipeline, UNet2DConditionModel

    stage2_full_unet_path = Path(args.stage2_full_unet_path).resolve() if args.stage2_full_unet_path else None
    if stage2_full_unet_path and not stage2_full_unet_path.exists():
        legacy = project_root / "output_full_4000" / "stage2-inpaint-stage1-full-to-full" / "final" / "unet"
        if legacy.exists():
            stage2_full_unet_path = legacy

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        safety_checker=None,
    )
    if stage2_full_unet_path:
        pipe.unet = UNet2DConditionModel.from_pretrained(str(stage2_full_unet_path), torch_dtype=dtype)
    if args.stage2_lora_path:
        pipe.load_lora_weights(args.stage2_lora_path)
    pipe.to(device)

    out_root = Path(args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    generated_rows: List[Dict] = []
    for idx, row in enumerate(rows, start=1):
        sample_id = row["sample_id"]
        if sample_id not in stage2_meta_map:
            raise KeyError(f"sample_id not found in stage2 metadata: {sample_id}")

        meta = stage2_meta_map[sample_id]
        pre_path = _resolve_path(row["pre_image"], project_root)
        mask_path = stage2_train_root / meta["mask"]
        prompt = meta.get("prompt") or "high-resolution satellite image"

        if not pre_path.exists():
            raise FileNotFoundError(f"missing pre image: {pre_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"missing mask image: {mask_path}")

        init_image = Image.open(pre_path).convert("RGB").resize((args.resolution, args.resolution), Image.LANCZOS)
        mask_bin = _mask_binary(mask_path, args.resolution)
        masked = _masked_input(init_image, mask_bin)

        for synth_seed in synth_seeds:
            out_path = out_root / args.stage2_route.replace("->", "_to_") / f"seed_{synth_seed}" / f"{sample_id}_synthetic.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)

            if out_path.exists() and not args.overwrite:
                pass
            else:
                seed_value = synth_seed + _stable_offset(sample_id)
                generator = torch.Generator(device=device).manual_seed(seed_value)
                raw_output = pipe(
                    prompt=prompt,
                    image=masked,
                    mask_image=mask_bin,
                    guidance_scale=args.guidance_scale,
                    num_inference_steps=args.num_inference_steps,
                    strength=args.strength,
                    generator=generator,
                ).images[0]
                if raw_output.size != init_image.size:
                    raw_output = raw_output.resize(init_image.size, Image.LANCZOS)
                final_image = _composite(raw_output, init_image, mask_bin, args.blend_mode, args.blend_sigma)
                final_image.save(out_path)

            generated_rows.append(
                {
                    "sample_id": sample_id,
                    "pre_image": row["pre_image"],
                    "post_image": _to_project_relative(out_path, project_root),
                    "label_mask": row["label_mask"],
                    "split": "train",
                    "source_type": "synthetic",
                    "event_id": row.get("event_id", sample_id.split("_")[0]),
                    "fewshot_level": row.get("fewshot_level", "unknown"),
                    "synth_seed": synth_seed,
                    "stage2_route": args.stage2_route,
                }
            )

        if idx % 20 == 0:
            print(f"generated {idx}/{len(rows)} samples")

    index_path = out_root / "synthetic_index.jsonl"
    existing = _load_existing_index(index_path)
    merged = _merge_index(existing, generated_rows)
    write_jsonl(str(index_path), merged)

    print(f"synthetic generation done: rows={len(generated_rows)}")
    print(f"synthetic index: {index_path} ({len(merged)} unique rows)")


if __name__ == "__main__":
    main()
