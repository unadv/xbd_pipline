import argparse
import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Tuple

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


def _mask_binary(mask_np: np.ndarray) -> Image.Image:
    mask_bin = np.where(mask_np > 0, 255, 0).astype(np.uint8)
    return Image.fromarray(mask_bin, mode="L")


def _composite(fg: Image.Image, bg: Image.Image, mask_bin: Image.Image,
               blend_mode: str, blend_sigma: float) -> Image.Image:
    if blend_mode == "hard":
        return Image.composite(fg, bg, mask_bin)
    if blend_mode == "none":
        return fg
    # soft: Gaussian-blur the mask for smooth boundary transition
    m = np.array(mask_bin).astype(np.float32) / 255.0
    if blend_sigma > 0:
        m = gaussian_filter(m, sigma=blend_sigma)
        m = np.clip(m, 0.0, 1.0)
    fg_arr = np.array(fg).astype(np.float32)
    bg_arr = np.array(bg).astype(np.float32)
    blended = (fg_arr * m[:, :, None] + bg_arr * (1 - m[:, :, None])).astype(np.uint8)
    return Image.fromarray(blended)


def _masked_input(init_image: Image.Image, mask_bin: Image.Image) -> Image.Image:
    rgb = np.array(init_image)
    m = np.array(mask_bin)
    out = rgb.copy()
    out[m > 0] = 0
    return Image.fromarray(out)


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


def _to_pre_stem(sample_id: str) -> str:
    if "_post_disaster" in sample_id:
        return sample_id.replace("_post_disaster", "_pre_disaster")
    if "_post_" in sample_id:
        return sample_id.replace("_post_", "_pre_", 1)
    return f"{sample_id}_pre"


def _load_mask(path: Path, resolution: int) -> np.ndarray:
    mask = Image.open(path).convert("L").resize((resolution, resolution), Image.NEAREST)
    return np.array(mask, dtype=np.uint8)


def _collect_sparse_backgrounds(
    stage2_root: Path,
    resolution: int,
    sparse_threshold: float,
    max_items: int,
) -> List[Tuple[Path, Path, float]]:
    targets_dir = stage2_root / "targets"
    pre_targets = sorted(targets_dir.glob("*_pre_disaster_target.png"))
    if not pre_targets:
        raise FileNotFoundError(f"no pre targets found in {targets_dir}")

    items: List[Tuple[Path, Path, float]] = []
    for tgt_path in pre_targets:
        mask_np = _load_mask(tgt_path, resolution)
        coverage = float((mask_np > 0).mean())
        if coverage <= sparse_threshold:
            pre_name = tgt_path.name.replace("_target.png", ".png")
            pre_img = stage2_root / "images" / pre_name
            if pre_img.exists():
                items.append((pre_img, tgt_path, coverage))

    if not items:
        raise RuntimeError("no sparse backgrounds found; try increasing --sparse_threshold")

    items.sort(key=lambda x: x[2])
    if max_items and len(items) > max_items:
        items = items[:max_items]
    return items


def _majority_label(values: np.ndarray) -> int:
    values = values[values > 0]
    if values.size == 0:
        return 1
    counts = np.bincount(values.astype(np.int64), minlength=5)
    return int(np.argmax(counts))


def _extract_components(
    mask_np: np.ndarray,
    min_area: int,
    max_area: int,
) -> List[Tuple[np.ndarray, int]]:
    try:
        from skimage.measure import label, regionprops
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "scikit-image is required for component extraction. "
            "Please install the project environment first."
        ) from exc

    binary = mask_np > 0
    if not np.any(binary):
        return []

    labels = label(binary)
    comps: List[Tuple[np.ndarray, int]] = []
    for region in regionprops(labels):
        if region.area < min_area or region.area > max_area:
            continue
        minr, minc, maxr, maxc = region.bbox
        comp_mask = region.image.astype(np.uint8)
        patch = mask_np[minr:maxr, minc:maxc]
        label_val = _majority_label(patch[comp_mask > 0])
        comps.append((comp_mask, label_val))
    return comps


def _collect_components(
    stage2_root: Path,
    resolution: int,
    min_area: int,
    max_area: int,
    max_components: int,
    max_sources: int,
    seed: int,
) -> List[Tuple[np.ndarray, int]]:
    rng = np.random.default_rng(seed)
    targets_dir = stage2_root / "targets"
    post_targets = sorted(targets_dir.glob("*_post_disaster_target.png"))
    if not post_targets:
        raise FileNotFoundError(f"no post targets found in {targets_dir}")

    if max_sources and len(post_targets) > max_sources:
        idx = rng.choice(len(post_targets), size=max_sources, replace=False)
        post_targets = [post_targets[i] for i in sorted(idx)]

    comps: List[Tuple[np.ndarray, int]] = []
    for path in post_targets:
        mask_np = _load_mask(path, resolution)
        comps.extend(_extract_components(mask_np, min_area=min_area, max_area=max_area))
        if max_components and len(comps) >= max_components:
            comps = comps[:max_components]
            break

    if not comps:
        raise RuntimeError("no components collected; adjust area thresholds")
    return comps


def _place_components(
    resolution: int,
    components: List[Tuple[np.ndarray, int]],
    rng: np.random.Generator,
    min_count: int,
    max_count: int,
    max_attempts: int,
    flip_prob: float,
    damage_label_mode: str,
    base_pre_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if max_count < min_count:
        max_count = min_count

    if base_pre_mask is None:
        pre_target = np.zeros((resolution, resolution), dtype=np.uint8)
        post_target = np.zeros((resolution, resolution), dtype=np.uint8)
        occupancy = np.zeros((resolution, resolution), dtype=np.uint8)
    else:
        pre_target = base_pre_mask.copy().astype(np.uint8)
        post_target = base_pre_mask.copy().astype(np.uint8)
        occupancy = (base_pre_mask > 0).astype(np.uint8)
    synth_mask = np.zeros((resolution, resolution), dtype=np.uint8)

    count = int(rng.integers(min_count, max_count + 1))
    for _ in range(count):
        comp_mask, comp_label = components[int(rng.integers(0, len(components)))]
        if rng.random() < flip_prob:
            comp_mask = np.flipud(comp_mask)
        if rng.random() < flip_prob:
            comp_mask = np.fliplr(comp_mask)

        h, w = comp_mask.shape
        if h >= resolution or w >= resolution:
            continue

        placed = False
        for _ in range(max_attempts):
            top = int(rng.integers(0, resolution - h))
            left = int(rng.integers(0, resolution - w))
            region = occupancy[top : top + h, left : left + w]
            if np.any(region & comp_mask):
                continue
            region[comp_mask > 0] = 1
            pre_target[top : top + h, left : left + w][comp_mask > 0] = 1

            label_val = comp_label
            if damage_label_mode == "force_change":
                if label_val in (0, 1):
                    label_val = 2
            elif damage_label_mode == "random_change":
                label_val = int(rng.choice([2, 3, 4]))

            post_target[top : top + h, left : left + w][comp_mask > 0] = label_val
            synth_mask[top : top + h, left : left + w][comp_mask > 0] = 1
            placed = True
            break
        if not placed:
            continue

    if not np.any(synth_mask):
        comp_mask, comp_label = components[int(rng.integers(0, len(components)))]
        h, w = comp_mask.shape
        if h < resolution and w < resolution:
            top = int(rng.integers(0, resolution - h))
            left = int(rng.integers(0, resolution - w))
            pre_target[top : top + h, left : left + w][comp_mask > 0] = 1
            label_val = comp_label
            if damage_label_mode == "force_change":
                if label_val in (0, 1):
                    label_val = 2
            elif damage_label_mode == "random_change":
                label_val = int(rng.choice([2, 3, 4]))
            post_target[top : top + h, left : left + w][comp_mask > 0] = label_val
            synth_mask[top : top + h, left : left + w][comp_mask > 0] = 1

    return pre_target, post_target, synth_mask


def parse_args():
    p = argparse.ArgumentParser(description="Generate Stage2 two-step synthetic pre/post pairs for Stage3")
    p.add_argument("--input_manifest", type=str, required=True)
    p.add_argument("--stage2_train_root", type=str, default="data_store/full/stage2/train")
    p.add_argument("--base_model", type=str, default="weights/base/stable-diffusion-inpainting")
    p.add_argument("--intact_lora_path", type=str, required=True)
    p.add_argument(
        "--damage_unet_path",
        type=str,
        default="output/stage2/full_4000/stage2-inpaint-base-full/final/unet",
    )
    p.add_argument("--output_root", type=str, default="data_store/full/stage3/synthetic_pairs")
    p.add_argument("--stage2_route", type=str, default="base->full")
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

    p.add_argument("--sparse_threshold", type=float, default=0.01)
    p.add_argument("--max_sparse_pool", type=int, default=800)

    p.add_argument("--min_components", type=int, default=5)
    p.add_argument("--max_components", type=int, default=25)
    p.add_argument("--min_component_area", type=int, default=36)
    p.add_argument("--max_component_area", type=int, default=5000)
    p.add_argument("--max_component_sources", type=int, default=800)
    p.add_argument("--max_component_cache", type=int, default=20000)
    p.add_argument("--component_seed", type=int, default=2026)
    p.add_argument("--max_place_attempts", type=int, default=20)
    p.add_argument("--flip_prob", type=float, default=0.3)
    p.add_argument(
        "--damage_label_mode",
        type=str,
        default="force_change",
        choices=["force_change", "keep", "random_change"],
    )

    p.add_argument(
        "--intact_prompt",
        type=str,
        default="high-resolution satellite image of intact urban buildings, intact rooftops, top-down nadir view, no damage, no debris",
    )
    p.add_argument(
        "--damage_prompt",
        type=str,
        default="high-resolution satellite image of damaged urban buildings, debris, collapsed roofs, top-down nadir view",
    )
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

    stage2_root = Path(args.stage2_train_root).resolve()
    if not stage2_root.exists():
        raise FileNotFoundError(f"stage2 train root not found: {stage2_root}")

    background_pool = _collect_sparse_backgrounds(
        stage2_root=stage2_root,
        resolution=args.resolution,
        sparse_threshold=args.sparse_threshold,
        max_items=args.max_sparse_pool,
    )
    print(f"sparse background pool: {len(background_pool)} images (threshold={args.sparse_threshold})")

    components = _collect_components(
        stage2_root=stage2_root,
        resolution=args.resolution,
        min_area=args.min_component_area,
        max_area=args.max_component_area,
        max_components=args.max_component_cache,
        max_sources=args.max_component_sources,
        seed=args.component_seed,
    )
    print(f"component library: {len(components)} building shapes")

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"generation device: {device}")

    dtype = torch.float32
    if device == "cuda":
        if args.mixed_precision == "fp16":
            dtype = torch.float16
        elif args.mixed_precision == "bf16":
            dtype = torch.bfloat16

    from diffusers import StableDiffusionInpaintPipeline, UNet2DConditionModel

    intact_lora_path = Path(args.intact_lora_path).resolve()
    if not intact_lora_path.exists():
        raise FileNotFoundError(f"intact LoRA path not found: {intact_lora_path}")

    damage_unet_path = Path(args.damage_unet_path).resolve() if args.damage_unet_path else None
    if damage_unet_path and not damage_unet_path.exists():
        legacy = project_root / "output_full_4000" / "stage2-inpaint-base-full" / "final" / "unet"
        if legacy.exists():
            damage_unet_path = legacy
    if damage_unet_path and not damage_unet_path.exists():
        raise FileNotFoundError(f"damage UNet path not found: {damage_unet_path}")

    intact_pipe = StableDiffusionInpaintPipeline.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        safety_checker=None,
    )
    intact_pipe.load_lora_weights(str(intact_lora_path))
    intact_pipe.to(device)

    damage_pipe = StableDiffusionInpaintPipeline.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        safety_checker=None,
    )
    if damage_unet_path:
        damage_pipe.unet = UNet2DConditionModel.from_pretrained(str(damage_unet_path), torch_dtype=dtype)
    damage_pipe.to(device)

    out_root = Path(args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    generated_rows: List[Dict] = []
    for idx, row in enumerate(rows, start=1):
        sample_id = row["sample_id"]
        event_id = row.get("event_id") or sample_id.split("_")[0]
        pre_stem = _to_pre_stem(sample_id)

        for synth_seed in synth_seeds:
            out_dir = out_root / args.stage2_route.replace("->", "_to_") / f"seed_{synth_seed}"
            img_dir = out_dir / "images"
            tgt_dir = out_dir / "targets"
            mask_dir = out_dir / "masks"
            img_dir.mkdir(parents=True, exist_ok=True)
            tgt_dir.mkdir(parents=True, exist_ok=True)
            mask_dir.mkdir(parents=True, exist_ok=True)

            pre_img_path = img_dir / f"{pre_stem}.png"
            post_img_path = img_dir / f"{sample_id}.png"
            pre_tgt_path = tgt_dir / f"{pre_stem}_target.png"
            post_tgt_path = tgt_dir / f"{sample_id}_target.png"
            mask_path = mask_dir / f"{sample_id}_mask.png"

            if (
                not args.overwrite
                and pre_img_path.exists()
                and post_img_path.exists()
                and pre_tgt_path.exists()
                and post_tgt_path.exists()
            ):
                pass
            else:
                seed_value = synth_seed + _stable_offset(sample_id)
                rng = np.random.default_rng(seed_value)

                bg_path, bg_tgt_path, _ = background_pool[int(rng.integers(0, len(background_pool)))]
                bg_img = Image.open(bg_path).convert("RGB").resize(
                    (args.resolution, args.resolution), Image.LANCZOS
                )
                bg_pre_mask = (_load_mask(bg_tgt_path, args.resolution) > 0).astype(np.uint8)

                pre_target, post_target, mask_bin = _place_components(
                    resolution=args.resolution,
                    components=components,
                    rng=rng,
                    min_count=args.min_components,
                    max_count=args.max_components,
                    max_attempts=args.max_place_attempts,
                    flip_prob=args.flip_prob,
                    damage_label_mode=args.damage_label_mode,
                    base_pre_mask=bg_pre_mask,
                )

                Image.fromarray(pre_target, mode="L").save(pre_tgt_path)
                Image.fromarray(post_target, mode="L").save(post_tgt_path)
                Image.fromarray((mask_bin * 255).astype(np.uint8), mode="L").save(mask_path)

                mask_bin_img = _mask_binary(mask_bin)

                masked_bg = _masked_input(bg_img, mask_bin_img)
                gen_intact = torch.Generator(device=device).manual_seed(seed_value + 1)
                raw_pre = intact_pipe(
                    prompt=args.intact_prompt,
                    image=masked_bg,
                    mask_image=mask_bin_img,
                    guidance_scale=args.guidance_scale,
                    num_inference_steps=args.num_inference_steps,
                    strength=args.strength,
                    generator=gen_intact,
                ).images[0]
                if raw_pre.size != bg_img.size:
                    raw_pre = raw_pre.resize(bg_img.size, Image.LANCZOS)
                synth_pre = _composite(raw_pre, bg_img, mask_bin_img, args.blend_mode, args.blend_sigma)
                synth_pre.save(pre_img_path)

                masked_pre = _masked_input(synth_pre, mask_bin_img)
                gen_damage = torch.Generator(device=device).manual_seed(seed_value + 7)
                raw_post = damage_pipe(
                    prompt=args.damage_prompt,
                    image=masked_pre,
                    mask_image=mask_bin_img,
                    guidance_scale=args.guidance_scale,
                    num_inference_steps=args.num_inference_steps,
                    strength=args.strength,
                    generator=gen_damage,
                ).images[0]
                if raw_post.size != synth_pre.size:
                    raw_post = raw_post.resize(synth_pre.size, Image.LANCZOS)
                synth_post = _composite(raw_post, synth_pre, mask_bin_img, args.blend_mode, args.blend_sigma)
                synth_post.save(post_img_path)

            generated_rows.append(
                {
                    "sample_id": sample_id,
                    "pre_image": _to_project_relative(pre_img_path, project_root),
                    "post_image": _to_project_relative(post_img_path, project_root),
                    "label_mask": _to_project_relative(post_tgt_path, project_root),
                    "split": "train",
                    "source_type": "synthetic",
                    "event_id": event_id,
                    "fewshot_level": row.get("fewshot_level", "unknown"),
                    "synth_seed": synth_seed,
                    "stage2_route": args.stage2_route,
                    "synthetic_mode": "two_step",
                    "mask_path": _to_project_relative(mask_path, project_root),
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
