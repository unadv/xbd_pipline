import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl


DAMAGE_PROMPTS = {
    2: "high-resolution satellite image of minor damaged buildings, top-down nadir view",
    3: "high-resolution satellite image of major damaged buildings, debris, damaged roofs, top-down nadir view",
    4: "high-resolution satellite image of destroyed buildings, collapsed roofs, debris, top-down nadir view",
}


def _resolve(path_str: str, root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else root / p


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def _stable_offset(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)


def _damage_mask_and_prompt(label_path: Path, size: int):
    label = Image.open(label_path).convert("L").resize((size, size), Image.NEAREST)
    arr = np.asarray(label, dtype=np.uint8)
    damage = ((arr >= 2) & (arr <= 4)).astype(np.uint8) * 255
    if damage.sum() == 0:
        building = (arr > 0).astype(np.uint8) * 255
        damage = building
    values = arr[(arr >= 2) & (arr <= 4)]
    if values.size == 0:
        level = 3
    else:
        counts = np.bincount(values.astype(np.int64), minlength=5)
        level = int(np.argmax(counts))
    return Image.fromarray(damage, mode="L"), DAMAGE_PROMPTS.get(level, DAMAGE_PROMPTS[3]), level


def _masked_input(image: Image.Image, mask: Image.Image) -> Image.Image:
    rgb = np.asarray(image).copy()
    m = np.asarray(mask)
    rgb[m > 0] = 0
    return Image.fromarray(rgb)


def _composite(fg: Image.Image, bg: Image.Image, mask: Image.Image) -> Image.Image:
    return Image.composite(fg, bg, mask)


def parse_args():
    p = argparse.ArgumentParser(description="Generate Stage2 LoRA synthetic posts from Stage3 manifest rows.")
    p.add_argument("--input_manifest", required=True)
    p.add_argument("--output_root", required=True)
    p.add_argument("--base_model", default="weights/base/stable-diffusion-inpainting")
    p.add_argument("--stage2_lora_path", required=True)
    p.add_argument("--stage2_route", default="stage2_lora32_damage_prompt")
    p.add_argument("--synth_seed", type=int, default=1001)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--num_inference_steps", type=int, default=20)
    p.add_argument("--guidance_scale", type=float, default=5.5)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--mixed_precision", choices=["fp16", "bf16", "fp32"], default="fp16")
    p.add_argument("--device", default="auto")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--project_root", default=str(ROOT))
    return p.parse_args()


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()

    import torch
    from diffusers import StableDiffusionInpaintPipeline

    rows = [
        r for r in read_jsonl(args.input_manifest)
        if r.get("split") == "train" and r.get("source_type") == "real"
    ]
    rows = sorted({r["sample_id"]: r for r in rows}.values(), key=lambda r: r["sample_id"])
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise RuntimeError("no train real rows found")

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if args.device == "auto" and not torch.cuda.is_available():
        device = "cpu"
    dtype = torch.float32
    if device == "cuda" and args.mixed_precision == "fp16":
        dtype = torch.float16
    elif device == "cuda" and args.mixed_precision == "bf16":
        dtype = torch.bfloat16

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        safety_checker=None,
    )
    pipe.load_lora_weights(args.stage2_lora_path)
    pipe.to(device)
    if hasattr(pipe, "enable_xformers_memory_efficient_attention"):
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

    out_root = Path(args.output_root).resolve()
    image_root = out_root / args.stage2_route / f"seed_{args.synth_seed}"
    image_root.mkdir(parents=True, exist_ok=True)

    generated: List[Dict] = []
    for idx, row in enumerate(rows, start=1):
        sample_id = row["sample_id"]
        out_path = image_root / f"{sample_id}_synthetic.png"
        pre_path = _resolve(row["pre_image"], project_root)
        label_path = _resolve(row["label_mask"], project_root)
        init = Image.open(pre_path).convert("RGB").resize((args.resolution, args.resolution), Image.LANCZOS)
        mask, prompt, level = _damage_mask_and_prompt(label_path, args.resolution)
        masked = _masked_input(init, mask)

        if not out_path.exists() or args.overwrite:
            generator = torch.Generator(device=device).manual_seed(args.synth_seed + _stable_offset(sample_id))
            raw = pipe(
                prompt=prompt,
                image=masked,
                mask_image=mask,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                strength=args.strength,
                generator=generator,
            ).images[0]
            if raw.size != init.size:
                raw = raw.resize(init.size, Image.LANCZOS)
            _composite(raw, init, mask).save(out_path)

        generated.append(
            {
                "sample_id": sample_id,
                "pre_image": row["pre_image"],
                "post_image": _rel(out_path, project_root),
                "label_mask": row["label_mask"],
                "split": "train",
                "source_type": "synthetic",
                "event_id": row.get("event_id", sample_id.split("_")[0]),
                "fewshot_level": row.get("fewshot_level", "600"),
                "synth_seed": args.synth_seed,
                "stage2_route": args.stage2_route,
                "damage_prompt_level": level,
            }
        )
        if idx % 20 == 0:
            print(f"generated {idx}/{len(rows)}", flush=True)

    index_path = out_root / "synthetic_index.jsonl"
    existing = read_jsonl(str(index_path)) if index_path.exists() else []
    merged: Dict[tuple, Dict] = {}
    for row in existing + generated:
        key = (row["sample_id"], row.get("synth_seed"), row.get("stage2_route"))
        merged[key] = row
    write_jsonl(str(index_path), list(merged.values()))
    summary = {
        "input_manifest": args.input_manifest,
        "output_root": str(out_root),
        "rows_generated": len(generated),
        "synthetic_index": str(index_path),
        "stage2_lora_path": args.stage2_lora_path,
        "num_inference_steps": args.num_inference_steps,
        "resolution": args.resolution,
    }
    (out_root / "generation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
