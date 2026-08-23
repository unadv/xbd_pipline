#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from diffusers import DiffusionPipeline

from neds_diffusers import NeDS


def parse_args():
    parser = argparse.ArgumentParser(description="Self-contained NeDS inference with native Diffusers.")
    parser.add_argument(
        "--base-model",
        type=str,
        default="sd2-community/stable-diffusion-2-1",
        help="Base Stable Diffusion model id/path.",
    )
    parser.add_argument(
        "--controlnet-dir",
        type=Path,
        default=Path("./nds_v1_tier3_512_diffusers_bf16"),
        help="Path to converted NeDS diffusers controlnet directory.",
    )
    parser.add_argument("--pre-image", type=Path, required=True, help="Path to pre-disaster RGB image.")
    parser.add_argument(
        "--post-mask",
        type=Path,
        required=True,
        help="Path to post mask (grayscale labels 0..4, RGB mask, or .pt tensor with shape [5,H,W]).",
    )
    parser.add_argument("--prompt", type=str, default="A satellite image of an urban area after a natural disaster.")
    parser.add_argument("--negative-prompt", type=str, default="")
    parser.add_argument("--event-label", type=int, default=0, help="Event id in [0,6].")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument(
        "--dtype",
        choices=["bf16", "fp16", "fp32"],
        default="bf16",
        help="Pipeline runtime dtype.",
    )
    parser.add_argument("--output", type=Path, default=Path("./neds_output.png"))
    return parser.parse_args()


def pick_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "bf16":
        return torch.bfloat16
    if dtype_name == "fp16":
        return torch.float16
    return torch.float32


def load_pre_image(path: Path, width: int, height: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((width, height), Image.BICUBIC)
    arr = np.asarray(image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    # VAE expects [-1, 1].
    return tensor * 2.0 - 1.0


def labels_to_onehot(labels: np.ndarray, num_classes: int = 5) -> np.ndarray:
    labels = np.clip(labels, 0, num_classes - 1).astype(np.int64)
    oh = np.eye(num_classes, dtype=np.float32)[labels]
    return np.transpose(oh, (2, 0, 1))


def load_post_mask(path: Path, width: int, height: int) -> torch.Tensor:
    if path.suffix.lower() == ".pt":
        mask = torch.load(path, map_location="cpu")
        if mask.ndim == 3:
            mask = mask.unsqueeze(0)
        if mask.ndim != 4 or mask.shape[1] != 5:
            raise ValueError(f"Expected .pt mask shape [5,H,W] or [B,5,H,W], got {tuple(mask.shape)}")
        return mask.float()

    image = Image.open(path).convert("L").resize((width, height), Image.NEAREST)
    labels = np.asarray(image)
    if labels.max() > 4:
        labels = np.rint(labels.astype(np.float32) / 255.0 * 4.0).astype(np.int64)
    onehot = labels_to_onehot(labels, num_classes=5)
    return torch.from_numpy(onehot).unsqueeze(0)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = pick_dtype(args.dtype)

    if args.event_label < 0 or args.event_label > 6:
        raise ValueError("--event-label must be in [0, 6].")

    controlnet = NeDS.from_pretrained(args.controlnet_dir, torch_dtype=dtype)
    custom_pipeline_path = str(Path(__file__).with_name("neds_diffusers.py"))
    pipe = DiffusionPipeline.from_pretrained(
        args.base_model,
        custom_pipeline=custom_pipeline_path,
        controlnet=controlnet,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.set_progress_bar_config(disable=False)

    pre_image = load_pre_image(args.pre_image, args.width, args.height).to(device=device, dtype=dtype)
    post_mask = load_post_mask(args.post_mask, args.width, args.height).to(device=device, dtype=dtype)
    event_label = torch.tensor([args.event_label], device=device, dtype=torch.int64)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    result = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        pre_image=pre_image,
        post_mask=post_mask,
        event_label=event_label,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
        height=args.height,
        width=args.width,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(args.output)
    print(f"Saved output image to: {args.output}")


if __name__ == "__main__":
    main()
