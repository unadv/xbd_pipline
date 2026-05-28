import argparse
import os
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline, UNet2DConditionModel


def parse_args():
    p = argparse.ArgumentParser(description="Stage1 inference")
    p.add_argument("--base_model", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--negative_prompt", type=str, default="")
    p.add_argument("--num_images", type=int, default=8)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lora_path", type=str, default=None)
    p.add_argument("--full_unet_path", type=str, default=None)
    p.add_argument("--mixed_precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    if device == "cuda":
        if args.mixed_precision == "fp16":
            dtype = torch.float16
        elif args.mixed_precision == "bf16":
            dtype = torch.bfloat16
    pipe = StableDiffusionPipeline.from_pretrained(args.base_model, torch_dtype=dtype, safety_checker=None)
    if args.full_unet_path:
        pipe.unet = UNet2DConditionModel.from_pretrained(args.full_unet_path, torch_dtype=dtype)
    if args.lora_path:
        pipe.load_lora_weights(args.lora_path)
    pipe.to(device)
    for i in range(args.num_images):
        generator = torch.Generator(device=device).manual_seed(args.seed + i)
        image = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt if args.negative_prompt else None,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        ).images[0]
        image.save(str(Path(args.output_dir) / f"sample_{i:03d}.png"))


if __name__ == "__main__":
    main()

