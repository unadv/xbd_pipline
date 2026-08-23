"""Evaluate Stage2 full UNet checkpoints on a fixed held-out set.

For each checkpoint:
  1. Load UNet weights (pytorch_model.bin from accelerator checkpoint)
  2. Generate images for fixed eval samples (balanced by damage_level)
  3. Run scripts/eval_inpaint_outputs.py to compute the 9-metric suite

Outputs per checkpoint:
  output/.../eval/<eval_name>/ckpt_<N>/
    generated/
    eval_index.jsonl
    metrics.json
"""

import argparse
import json
import math
import os
import os.path
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionInpaintPipeline, UNet2DConditionModel
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="weights/base/stable-diffusion-inpainting")
    p.add_argument("--ckpt_root", required=True, help="Dir containing checkpoint-N subdirs")
    p.add_argument("--ckpt_steps", type=str, default=None,
                   help="Comma-separated step numbers; default = all checkpoint-N dirs")
    p.add_argument("--data_root", required=True, help="Dataset root for sample paths")
    p.add_argument("--eval_metadata", required=True, help="Metadata jsonl with eval samples")
    p.add_argument("--output_dir", required=True, help="Where to write per-ckpt eval results")
    p.add_argument("--n_samples", type=int, default=256)
    p.add_argument("--group_by", default="damage_level")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--num_inference_steps", type=int, default=20)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def join_path(base, rel):
    return Path(os.path.normpath(os.path.join(str(base), rel)))


def select_eval_samples(metadata_path, n, seed, group_by):
    rows = [json.loads(l) for l in open(metadata_path) if l.strip()]
    by = defaultdict(list)
    for r in rows:
        by[r.get(group_by, "unknown")].append(r)
    rng = random.Random(seed)
    per_g = max(1, n // len(by))
    out = []
    for samples in by.values():
        rng.shuffle(samples)
        out.extend(samples[:per_g])
    rng.shuffle(out)
    return out[:n]


def generate_for_checkpoint(ckpt_step, args, eval_samples, ckpt_out_dir):
    gen_dir = ckpt_out_dir / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    eval_index_p = ckpt_out_dir / "eval_index.jsonl"

    # load pipeline + override unet
    base = ROOT / args.base_model
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        str(base), safety_checker=None, requires_safety_checker=False,
        torch_dtype=torch.float16,
    ).to(args.device)
    pipe.set_progress_bar_config(disable=True)

    ckpt_state = ROOT / args.ckpt_root / f"checkpoint-{ckpt_step}" / "pytorch_model.bin"
    state = torch.load(str(ckpt_state), map_location="cpu")
    pipe.unet.load_state_dict(state, strict=False)
    pipe.unet.to(args.device, dtype=torch.float16)
    del state

    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    data_root = ROOT / args.data_root

    index_rows = []
    for i, s in enumerate(eval_samples):
        cond_p = join_path(data_root, s["condition_image"])
        mask_p = join_path(data_root, s["mask"])
        target_rel = s.get("target_composite", s.get("target_image", s["condition_image"]))
        target_p = join_path(data_root, target_rel)
        if not cond_p.exists() or not mask_p.exists() or not target_p.exists():
            continue
        cond_img = Image.open(cond_p).convert("RGB").resize((512, 512))
        mask_img = Image.open(mask_p).convert("L").resize((512, 512))
        prompt = s.get("prompt", "")
        with torch.autocast("cuda", dtype=torch.float16):
            out = pipe(prompt=prompt, image=cond_img, mask_image=mask_img,
                       num_inference_steps=args.num_inference_steps,
                       guidance_scale=args.guidance_scale,
                       generator=generator).images[0]
        gp = gen_dir / f"{i:04d}_{s.get('damage_level','')}.png"
        out.save(gp)
        index_rows.append({
            "generated_image": str(gp),
            "target_image": str(target_p),
            "condition_image": str(cond_p),
            "mask": str(mask_p),
            "damage_level": s.get("damage_level", ""),
            "dataset": s.get("damage_level", ""),
            "split": "val",
        })

    with eval_index_p.open("w") as f:
        for r in index_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    del pipe
    torch.cuda.empty_cache()
    return eval_index_p


def run_metrics(eval_index_p, ckpt_out_dir, device):
    out_json = ckpt_out_dir / "metrics.json"
    cmd = [
        sys.executable, str(ROOT / "scripts" / "eval_inpaint_outputs.py"),
        "--eval_index", str(eval_index_p),
        "--output_json", str(out_json),
        "--crop_pad", "64", "--crop_min_size", "128", "--crop_mode", "bbox",
        "--compute_lpips", "--compute_fid_kid", "--compute_cmmd",
        "--device", device,
        "--lpips_net", "alex",
        "--clip_model_name_or_path", "openai/clip-vit-base-patch32",
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    return out_json


def main():
    args = parse_args()
    out_root = ROOT / args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)

    # pick checkpoints
    ckpt_root = ROOT / args.ckpt_root
    if args.ckpt_steps:
        steps = [int(x) for x in args.ckpt_steps.split(",")]
    else:
        steps = sorted(int(p.name.split("-")[1]) for p in ckpt_root.glob("checkpoint-*"))
    print(f"checkpoints: {steps}")

    # pick eval samples (once, shared across ckpts)
    eval_samples = select_eval_samples(
        str(ROOT / args.eval_metadata), args.n_samples, args.seed, args.group_by
    )
    print(f"eval samples: {len(eval_samples)} (group_by={args.group_by})")

    for step in steps:
        ckpt_out = out_root / f"ckpt_{step}"
        if (ckpt_out / "metrics.json").exists():
            print(f"  ckpt_{step}: skip (already done)")
            continue
        print(f"  ckpt_{step}: generating...", flush=True)
        idx_p = generate_for_checkpoint(step, args, eval_samples, ckpt_out)
        print(f"  ckpt_{step}: scoring...", flush=True)
        run_metrics(idx_p, ckpt_out, args.device)
        print(f"  ckpt_{step}: done", flush=True)

    print("\n=== summary ===")
    print(f"{'ckpt':>8}  {'m_psnr':>7}  {'m_ssim':>7}  {'m_l1':>6}  {'m_lpips':>7}  {'c_lpips':>7}  {'c_cmmd':>7}  {'c_fid':>6}")
    for step in steps:
        mj = out_root / f"ckpt_{step}" / "metrics.json"
        if not mj.exists():
            print(f"  ckpt_{step}: missing metrics.json"); continue
        r = json.load(open(mj))
        s = r["summary"]; d = r["distribution_metrics"]
        cd = d.get("crop", {})
        fid = cd.get("fid", float("nan")) if cd.get("status") == "ok" else float("nan")
        print(f"  {step:>6}  {s['mask_psnr']['mean']:>7.3f}  {s['mask_ssim']['mean']:>7.4f}  "
              f"{s['mask_l1']['mean']:>6.4f}  {s['mask_lpips']['mean']:>7.4f}  "
              f"{s['crop_lpips']['mean']:>7.4f}  {d['cmmd_crop']['cmmd']:>7.4f}  {fid:>6.2f}")


if __name__ == "__main__":
    main()
