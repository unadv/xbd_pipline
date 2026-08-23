"""Generate counterfactual synthetic xBD post-disaster images for Stage3.

For each xBD 1024 pre-disaster image:
  1. Parse no_damage building footprints from xBD target mask
  2. Sample K connected components (default: 2 destroyed + 2 major + 1 minor)
  3. Per damage_level, merge cc into a single mask (if bbox fits in crop) or
     run separate inference per cc; use mask-aware crop on 1024
  4. Run Stage2 ckpt-7000 inference with the corresponding damage prompt
  5. Paste generated region back to 1024 synthetic_post
  6. Update target mask: converted no_damage (1) -> destroyed(4)/major(3)/minor(2)
  7. Output (synthetic_post.png, modified_target.png, manifest entry)

Counterfactual: original buildings were no_damage in reality; we synthesize
their damaged appearance to augment minority classes.
"""

import argparse
import json
import os
import os.path
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.measure import label, regionprops
from diffusers import StableDiffusionInpaintPipeline

ROOT = Path(__file__).resolve().parents[1]

# xBD damage class IDs (in target.png single-channel)
CLS_BG = 0
CLS_NO_DAMAGE = 1
CLS_MINOR = 2
CLS_MAJOR = 3
CLS_DESTROYED = 4

# tier3 mask is RGB-encoded
COLOR_TO_CLS = {
    (0, 0, 0): CLS_BG,
    (180, 169, 150): CLS_NO_DAMAGE,
    (12, 185, 193): CLS_MINOR,
    (244, 137, 36): CLS_MAJOR,
    (248, 90, 64): CLS_DESTROYED,
}

DAMAGE_PROMPTS = {
    CLS_MINOR:     "high-resolution satellite image of slightly damaged urban buildings, minor roof damage, light debris, top-down nadir view",
    CLS_MAJOR:     "high-resolution satellite image of heavily damaged urban buildings, major roof collapse, heavy debris, top-down nadir view",
    CLS_DESTROYED: "high-resolution satellite image of destroyed urban buildings, collapsed structures, severe debris, top-down nadir view",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="weights/base/stable-diffusion-inpainting")
    p.add_argument("--stage2_ckpt",
                   default="output/stage2/finetune/xbd_damage_prompt_from_stage1_full_unet_10000steps/checkpoints/checkpoint-7000/pytorch_model.bin")
    p.add_argument("--xbd_train_root", default="data_store/stage2/raw/xbd_train")
    p.add_argument("--xbd_tier3_root", default="data_store/stage2/raw/xbd_tier3")
    p.add_argument("--output_root", default="data_store/stage3/synthetic_counterfactual")
    p.add_argument("--per_image_destroyed", type=int, default=2)
    p.add_argument("--per_image_major", type=int, default=2)
    p.add_argument("--per_image_minor", type=int, default=1)
    p.add_argument("--min_cc_area", type=int, default=100)
    p.add_argument("--crop_size", type=int, default=512)
    p.add_argument("--num_inference_steps", type=int, default=20)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max_images", type=int, default=0, help="0 = all; >0 = smoke test")
    p.add_argument("--resume", action="store_true", help="Skip images that already have output.")
    return p.parse_args()


def load_target_mask(target_path: Path) -> np.ndarray:
    """Return HxW uint8 array of class IDs (0=bg, 1=no_damage, 2/3/4=damage)."""
    img = Image.open(target_path)
    if img.mode == 'L':
        return np.array(img, dtype=np.uint8)
    arr_rgb = np.array(img.convert('RGB'), dtype=np.uint8)
    out = np.zeros(arr_rgb.shape[:2], dtype=np.uint8)
    for color, cls in COLOR_TO_CLS.items():
        m = np.all(arr_rgb == np.array(color), axis=2)
        out[m] = cls
    return out


def find_target_path(split_root: Path, image_id: str) -> Path:
    """Find the post-disaster target for an image_id under various conventions."""
    # train: targets/<id>_post_disaster_target.png (L mode)
    cand1 = split_root / "targets" / f"{image_id}_post_disaster_target.png"
    if cand1.exists():
        return cand1
    # tier3: masks/<id>_post_disaster_rgb.png (RGB mode)
    cand2 = split_root / "masks" / f"{image_id}_post_disaster_rgb.png"
    if cand2.exists():
        return cand2
    raise FileNotFoundError(f"target not found for {image_id} under {split_root}")


def collect_all_images() -> list:
    """Return [(split, image_id, pre_path, target_path)] for all unique images."""
    out = []
    for split, root_name in [("xbd_train", "stage2/raw/xbd_train"), ("xbd_tier3", "stage2/raw/xbd_tier3")]:
        root = ROOT / "data_store" / root_name
        for pre in sorted((root / "images").glob("*_pre_disaster.png")):
            image_id = pre.stem.replace("_pre_disaster", "")
            try:
                target = find_target_path(root, image_id)
            except FileNotFoundError:
                continue
            out.append((split, image_id, pre, target))
    return out


def sample_cc(mask: np.ndarray, min_area: int, k: int, rng: random.Random) -> list:
    """Find connected components in binary mask, return list of bool masks for k sampled cc."""
    labeled = label(mask)
    cands = [r for r in regionprops(labeled) if r.area >= min_area]
    if not cands:
        return []
    rng.shuffle(cands)
    out = []
    for r in cands[:k]:
        cc_mask = labeled == r.label
        out.append((cc_mask, r.bbox))  # bbox=(minr,minc,maxr,maxc)
    return out


def merge_cc_to_mask(cc_list: list, src_size: int = 1024) -> tuple:
    """Try to merge cc into a single mask whose bbox fits in 512.
    Returns list of (merged_mask, merged_bbox) groups."""
    if not cc_list:
        return []
    groups = []
    for cc_mask, bbox in cc_list:
        placed = False
        for g in groups:
            # try merge into this group
            new_mask = g['mask'] | cc_mask
            ys, xs = np.where(new_mask)
            if ys.size == 0:
                continue
            bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            if bw <= 512 and bh <= 512:
                g['mask'] = new_mask
                g['cc_masks'].append(cc_mask)
                placed = True
                break
        if not placed:
            groups.append({'mask': cc_mask.copy(), 'cc_masks': [cc_mask]})
    return groups


def mask_aware_crop_box(mask: np.ndarray, src_size: int, crop_size: int, rng: random.Random) -> tuple:
    """Pick (y0, x0, y1, x1) crop that contains the mask centroid with jitter."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return (0, 0, crop_size, crop_size)
    cy, cx = int(ys.mean()), int(xs.mean())
    jitter = crop_size // 6
    y0 = cy - crop_size // 2 + rng.randint(-jitter, jitter)
    x0 = cx - crop_size // 2 + rng.randint(-jitter, jitter)
    y0 = max(0, min(src_size - crop_size, y0))
    x0 = max(0, min(src_size - crop_size, x0))
    return (y0, x0, y0 + crop_size, x0 + crop_size)


def run_one_image(pipe, args, split, image_id, pre_path, target_path, rng):
    pre_img = Image.open(pre_path).convert('RGB')   # 1024
    target = load_target_mask(target_path)           # 1024 HxW uint8
    H, W = target.shape

    # 1. find no_damage cc
    no_dmg_mask = (target == CLS_NO_DAMAGE)
    if no_dmg_mask.sum() == 0:
        return None   # skip

    # 2. sample by damage level (each independently, no overlap)
    plan = [
        (CLS_DESTROYED, args.per_image_destroyed),
        (CLS_MAJOR, args.per_image_major),
        (CLS_MINOR, args.per_image_minor),
    ]
    # find all cc once, then split among levels
    labeled = label(no_dmg_mask)
    cands = [(r.label, r.area, (labeled == r.label)) for r in regionprops(labeled) if r.area >= args.min_cc_area]
    if not cands:
        return None
    rng.shuffle(cands)
    cursor = 0
    assignments = []  # list of (damage_level, cc_mask)
    for lvl, k in plan:
        for _ in range(k):
            if cursor >= len(cands):
                break
            assignments.append((lvl, cands[cursor][2]))
            cursor += 1

    if not assignments:
        return None

    # 3. group by damage_level, merge cc per group
    synthetic_post = np.array(pre_img).copy()
    new_target = target.copy()
    inference_count = 0

    for lvl in [CLS_DESTROYED, CLS_MAJOR, CLS_MINOR]:
        lvl_ccs = [(cc, cc.nonzero()[0].min() if cc.any() else 0) for (l, cc) in assignments if l == lvl]
        if not lvl_ccs:
            continue
        # to keep simple, just merge to single mask per level and run once if bbox fits, else per-cc
        ccs_only = [cc for cc, _ in lvl_ccs]
        merged_mask = np.zeros_like(target, dtype=bool)
        for cc in ccs_only:
            merged_mask |= cc
        ys, xs = np.where(merged_mask)
        if ys.size == 0:
            continue
        bw = xs.max() - xs.min() + 1
        bh = ys.max() - ys.min() + 1
        groups = []
        if bw <= args.crop_size and bh <= args.crop_size:
            groups.append({'mask': merged_mask})
        else:
            for cc in ccs_only:
                groups.append({'mask': cc})

        prompt = DAMAGE_PROMPTS[lvl]
        for g in groups:
            mask_full = g['mask']
            y0, x0, y1, x1 = mask_aware_crop_box(mask_full, src_size=H, crop_size=args.crop_size, rng=rng)
            pre_crop = pre_img.crop((x0, y0, x1, y1))
            mask_crop = Image.fromarray((mask_full[y0:y1, x0:x1].astype(np.uint8) * 255), mode='L')

            generator = torch.Generator(device=args.device).manual_seed(rng.randint(0, 2**31 - 1))
            with torch.autocast("cuda", dtype=torch.float16):
                gen = pipe(
                    prompt=prompt, image=pre_crop, mask_image=mask_crop,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale, generator=generator,
                ).images[0]
            inference_count += 1
            gen_np = np.array(gen)

            # paste back only inside mask
            mask_bin = mask_full[y0:y1, x0:x1]
            synthetic_post[y0:y1, x0:x1][mask_bin] = gen_np[mask_bin]

            # update target labels for cc within this group
            new_target[mask_full] = lvl

    # save
    out_split_dir = Path(args.output_root) / split
    img_dir = ROOT / out_split_dir / "images"
    tgt_dir = ROOT / out_split_dir / "targets"
    img_dir.mkdir(parents=True, exist_ok=True)
    tgt_dir.mkdir(parents=True, exist_ok=True)
    post_out = img_dir / f"{image_id}_post_disaster.png"
    tgt_out = tgt_dir / f"{image_id}_post_disaster_target.png"
    Image.fromarray(synthetic_post).save(post_out)
    Image.fromarray(new_target).save(tgt_out)

    return {
        "split": split,
        "image_id": image_id,
        "pre_path": str(pre_path.relative_to(ROOT)),
        "synthetic_post_path": str(post_out.relative_to(ROOT)),
        "modified_target_path": str(tgt_out.relative_to(ROOT)),
        "original_target_path": str(target_path.relative_to(ROOT)),
        "n_assignments": len(assignments),
        "n_inferences": inference_count,
    }


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    out_root = ROOT / args.output_root
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.jsonl"

    # load pipeline once
    print("loading pipeline...", flush=True)
    base = ROOT / args.base_model
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        str(base), safety_checker=None, requires_safety_checker=False,
        torch_dtype=torch.float16,
    ).to(args.device)
    pipe.set_progress_bar_config(disable=True)

    ckpt_path = ROOT / args.stage2_ckpt
    state = torch.load(str(ckpt_path), map_location="cpu")
    pipe.unet.load_state_dict(state, strict=False)
    pipe.unet.to(args.device, dtype=torch.float16)
    del state
    print("pipeline ready", flush=True)

    images = collect_all_images()
    if args.max_images > 0:
        images = images[:args.max_images]
    print(f"total images: {len(images)}", flush=True)

    # resume support
    done_ids = set()
    if args.resume and manifest_path.exists():
        for l in manifest_path.open():
            r = json.loads(l)
            done_ids.add((r['split'], r['image_id']))
        print(f"resume: skip {len(done_ids)} done", flush=True)

    skipped, ok = 0, 0
    fp = manifest_path.open("a" if args.resume else "w")
    for i, (split, image_id, pre_path, target_path) in enumerate(images):
        if (split, image_id) in done_ids:
            continue
        try:
            r = run_one_image(pipe, args, split, image_id, pre_path, target_path, rng)
            if r is None:
                skipped += 1
                continue
            fp.write(json.dumps(r) + "\n")
            fp.flush()
            ok += 1
        except Exception as exc:
            print(f"[err] {image_id}: {exc}", flush=True)
            skipped += 1
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(images)}  ok={ok} skipped={skipped}", flush=True)
    fp.close()
    print(f"done. ok={ok} skipped={skipped}  manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
