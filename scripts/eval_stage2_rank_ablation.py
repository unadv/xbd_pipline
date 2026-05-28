"""
Evaluate LoRA rank ablation for stage2 inpainting.
Metrics: masked SSIM, masked PSNR, masked LPIPS (if available)
on a fixed set of damaged test samples.

Usage:
    python scripts/eval_stage2_rank_ablation.py \
        --output_json results/stage2/rank_ablation/metrics.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionInpaintPipeline, UNet2DConditionModel
from PIL import Image
from tqdm import tqdm

try:
    from skimage.metrics import structural_similarity as ssim
    from skimage.metrics import peak_signal_noise_ratio as psnr
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

try:
    import lpips as lpips_lib
    HAS_LPIPS = True
except ImportError:
    HAS_LPIPS = False

ROOT = Path(__file__).resolve().parents[1]

BASE_MODEL   = ROOT / "weights/base/stable-diffusion-inpainting"
TEST_ROOT    = ROOT / "data_store/full/stage2/test"
TEST_META    = TEST_ROOT / "metadata_damaged_only.jsonl"
OUTPUT_ROOT  = ROOT / "results/stage2/rank_ablation"
LORA_ROOT    = ROOT / "output/stage2/rank_ablation"

PROMPT = "high-resolution satellite image of urban buildings after disaster, damaged rooftops, debris, top-down nadir view"
SEED   = 42
STEPS  = 30
GUIDANCE = 7.5
MAX_SAMPLES = 200   # cap for speed; set 0 for all


VARIANTS = {
    "no_lora":  {"lora_path": None,                        "full_unet_path": None},
    "rank_4":   {"lora_path": LORA_ROOT / "rank4/final",   "full_unet_path": None},
    "rank_8":   {"lora_path": LORA_ROOT / "rank8/final",   "full_unet_path": None},
    "rank_16":  {"lora_path": LORA_ROOT / "rank16/final",  "full_unet_path": None},
    "rank_32":  {"lora_path": LORA_ROOT / "rank32/final",  "full_unet_path": None},
    "full_unet":{"lora_path": None,
                 "full_unet_path": ROOT / "output/stage2/full_4000/stage2-inpaint-base-full/final/unet"},
    "full_unet_dmg": {"lora_path": None,
                      "full_unet_path": ROOT / "output/stage2/fullunet_damage_only/final_4000/final/unet"},
}


def load_pipeline(lora_path=None, full_unet_path=None):
    dtype = torch.float16
    if full_unet_path and Path(full_unet_path).exists():
        unet = UNet2DConditionModel.from_pretrained(str(full_unet_path), torch_dtype=dtype)
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            str(BASE_MODEL), unet=unet, torch_dtype=dtype, safety_checker=None)
    else:
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            str(BASE_MODEL), torch_dtype=dtype, safety_checker=None)
        if lora_path and Path(lora_path).exists():
            pipe.unet.load_attn_procs(str(lora_path))
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_image(path, size=512):
    return Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)


def load_mask_binary(path, size=512):
    arr = np.array(Image.open(path).convert("L").resize((size, size), Image.NEAREST))
    return (arr > 0).astype(np.uint8)


def composite(gen_arr, cond_arr, mask_bin):
    out = cond_arr.copy()
    out[mask_bin > 0] = gen_arr[mask_bin > 0]
    return out


def compute_metrics(gen_arr, target_arr, mask_bin, lpips_fn=None):
    if mask_bin.sum() == 0:
        return None

    gen_m   = gen_arr[mask_bin > 0].astype(np.float32)
    tgt_m   = target_arr[mask_bin > 0].astype(np.float32)

    # PSNR on masked pixels
    mse = np.mean((gen_m - tgt_m) ** 2)
    masked_psnr = 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else 100.0

    # SSIM on bounding-box crop of mask
    ys, xs = np.where(mask_bin)
    y1, y2 = ys.min(), ys.max() + 1
    x1, x2 = xs.min(), xs.max() + 1
    crop_g = gen_arr[y1:y2, x1:x2]
    crop_t = target_arr[y1:y2, x1:x2]
    win = min(crop_g.shape[0], crop_g.shape[1], 7)
    if win < 3:
        win = 3
    if win % 2 == 0:
        win -= 1
    masked_ssim = ssim(crop_g, crop_t, channel_axis=2,
                       data_range=255, win_size=win) if HAS_SKIMAGE else None

    # LPIPS on full 512x512 (masked region only via zeroing outside)
    masked_lpips = None
    if lpips_fn is not None:
        def to_lpips_tensor(arr):
            t = torch.from_numpy(arr).float().permute(2, 0, 1).unsqueeze(0) / 127.5 - 1
            return t.cuda()
        masked_only_g = np.zeros_like(gen_arr)
        masked_only_t = np.zeros_like(target_arr)
        masked_only_g[mask_bin > 0] = gen_arr[mask_bin > 0]
        masked_only_t[mask_bin > 0] = target_arr[mask_bin > 0]
        with torch.no_grad():
            masked_lpips = float(lpips_fn(to_lpips_tensor(masked_only_g),
                                          to_lpips_tensor(masked_only_t)).item())

    return {
        "masked_psnr": float(masked_psnr),
        "masked_ssim": float(masked_ssim) if masked_ssim is not None else None,
        "masked_lpips": masked_lpips,
        "mask_coverage": float(mask_bin.mean()),
    }


def run_variant(name, cfg, records, lpips_fn):
    print(f"\n{'='*50}\nVariant: {name}")
    lora_path = cfg["lora_path"]
    full_unet_path = cfg["full_unet_path"]

    # Skip if weights don't exist (except no_lora)
    if name != "no_lora":
        check = full_unet_path or lora_path
        if check and not Path(check).exists():
            print(f"  SKIP: weights not found at {check}")
            return None

    pipe = load_pipeline(lora_path, full_unet_path)
    gen_torch = torch.Generator("cuda").manual_seed(SEED)

    per_sample = []
    for rec in tqdm(records, desc=name):
        cond_img  = load_image(TEST_ROOT / rec["condition_image"])
        target_img = load_image(TEST_ROOT / rec["target_image"])
        mask_bin  = load_mask_binary(TEST_ROOT / rec["mask"])

        if mask_bin.sum() == 0:
            continue

        mask_pil = Image.fromarray((mask_bin * 255).astype(np.uint8))
        gen_torch.manual_seed(SEED)
        gen_img = pipe(
            prompt=PROMPT, image=cond_img, mask_image=mask_pil,
            height=512, width=512,
            num_inference_steps=STEPS, guidance_scale=GUIDANCE,
            generator=gen_torch,
        ).images[0]

        # Hard composite: preserve non-masked area exactly
        gen_arr    = np.array(gen_img)
        cond_arr   = np.array(cond_img)
        target_arr = np.array(target_img)
        comp_arr   = composite(gen_arr, cond_arr, mask_bin)

        m = compute_metrics(comp_arr, target_arr, mask_bin, lpips_fn)
        if m:
            per_sample.append(m)

    del pipe
    torch.cuda.empty_cache()

    if not per_sample:
        return None

    def avg(key):
        vals = [s[key] for s in per_sample if s[key] is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "n": len(per_sample),
        "masked_psnr_mean":  avg("masked_psnr"),
        "masked_ssim_mean":  avg("masked_ssim"),
        "masked_lpips_mean": avg("masked_lpips"),
        "mask_coverage_mean": avg("mask_coverage"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output_json", type=str,
                   default=str(OUTPUT_ROOT / "metrics.json"))
    p.add_argument("--max_samples", type=int, default=MAX_SAMPLES)
    args = p.parse_args()

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)

    records = [json.loads(l) for l in open(TEST_META)]
    if args.max_samples > 0:
        records = records[:args.max_samples]
    print(f"Evaluating on {len(records)} damaged test samples")

    lpips_fn = None
    if HAS_LPIPS:
        lpips_fn = lpips_lib.LPIPS(net="alex").cuda()
        print("LPIPS enabled (alex)")
    else:
        print("LPIPS disabled (pip install lpips)")

    results = {}
    for name, cfg in VARIANTS.items():
        r = run_variant(name, cfg, records, lpips_fn)
        if r:
            results[name] = r
            print(f"  PSNR={r['masked_psnr_mean']:.2f}  "
                  f"SSIM={r['masked_ssim_mean']:.4f}  "
                  f"LPIPS={r['masked_lpips_mean']}")

    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {args.output_json}")

    # Print summary table
    print("\n=== Summary ===")
    print(f"{'Variant':<12} {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8} {'N':>5}")
    print("-" * 45)
    for name, r in results.items():
        lpips_str = f"{r['masked_lpips_mean']:.4f}" if r['masked_lpips_mean'] is not None else "  N/A "
        print(f"{name:<12} {r['masked_psnr_mean']:>8.2f} {r['masked_ssim_mean']:>8.4f} "
              f"{lpips_str:>8} {r['n']:>5}")


if __name__ == "__main__":
    main()
