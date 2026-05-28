import argparse
from pathlib import Path

import torch
from diffusers import UNet2DConditionModel


def parse_args():
    parser = argparse.ArgumentParser(description="Export an Accelerate UNet state dict checkpoint to diffusers format.")
    parser.add_argument("--base_model", required=True, help="Base inpainting model directory.")
    parser.add_argument("--checkpoint_state", required=True, help="Path to pytorch_model.bin state dict.")
    parser.add_argument("--output_dir", required=True, help="Output directory for UNet save_pretrained.")
    return parser.parse_args()


def main():
    args = parse_args()
    base_model = Path(args.base_model)
    checkpoint_state = Path(args.checkpoint_state)
    output_dir = Path(args.output_dir)

    unet = UNet2DConditionModel.from_pretrained(str(base_model), subfolder="unet")
    state = torch.load(str(checkpoint_state), map_location="cpu")
    missing, unexpected = unet.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing={missing[:10]} unexpected={unexpected[:10]}")
    output_dir.mkdir(parents=True, exist_ok=True)
    unet.to(torch.float32).save_pretrained(str(output_dir))
    print(f"exported {checkpoint_state} -> {output_dir}")


if __name__ == "__main__":
    main()
