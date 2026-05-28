import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vendor" / "diffusers_v0_36_0" / "examples" / "text_to_image" / "train_text_to_image_lora.py"


def parse_args():
    p = argparse.ArgumentParser(description="Stage1 LoRA training wrapper (official diffusers baseline)")
    p.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    p.add_argument("--train_data_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--train_batch_size", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--max_train_steps", type=int, default=None)
    p.add_argument("--num_train_epochs", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--lr_scheduler", type=str, default="cosine")
    p.add_argument("--lr_warmup_steps", type=int, default=0)
    p.add_argument("--mixed_precision", type=str, default="fp16")
    p.add_argument("--checkpointing_steps", type=int, default=500)
    p.add_argument("--checkpoints_total_limit", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataloader_num_workers", type=int, default=4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--validation_prompt", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if not VENDOR.exists():
        raise FileNotFoundError(f"vendor baseline script not found: {VENDOR}")
    train_data_dir = Path(args.train_data_dir)
    if not (train_data_dir / "metadata.jsonl").exists():
        raise FileNotFoundError(f"missing metadata.jsonl in {train_data_dir}")

    accelerate_bin = Path(sys.prefix).resolve() / "bin" / "accelerate"
    cmd = [
        str(accelerate_bin) if accelerate_bin.exists() else "accelerate",
        "launch",
        "--num_processes",
        "1",
        "--num_machines",
        "1",
        "--mixed_precision",
        args.mixed_precision,
        str(VENDOR),
        "--pretrained_model_name_or_path",
        args.pretrained_model_name_or_path,
        "--train_data_dir",
        str(train_data_dir),
        "--output_dir",
        args.output_dir,
        "--caption_column",
        "text",
        "--resolution",
        str(args.resolution),
        "--train_batch_size",
        str(args.train_batch_size),
        "--gradient_accumulation_steps",
        str(args.gradient_accumulation_steps),
        "--num_train_epochs",
        str(args.num_train_epochs),
        "--learning_rate",
        str(args.learning_rate),
        "--lr_scheduler",
        args.lr_scheduler,
        "--lr_warmup_steps",
        str(args.lr_warmup_steps),
        "--mixed_precision",
        args.mixed_precision,
        "--checkpointing_steps",
        str(args.checkpointing_steps),
        "--checkpoints_total_limit",
        str(args.checkpoints_total_limit),
        "--seed",
        str(args.seed),
        "--dataloader_num_workers",
        str(args.dataloader_num_workers),
        "--rank",
        str(args.rank),
    ]
    if args.validation_prompt:
        cmd += ["--validation_prompt", args.validation_prompt]
    if args.max_train_steps is not None:
        cmd += ["--max_train_steps", str(args.max_train_steps)]
    subprocess.run(cmd, check=True, cwd=str(ROOT), env=os.environ.copy())


if __name__ == "__main__":
    main()
