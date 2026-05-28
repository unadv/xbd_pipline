import argparse
import os
import shutil
from pathlib import Path


def _rm_path(path: Path):
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
        return
    if path.is_dir():
        shutil.rmtree(path)


def _link_or_copy_file(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        _rm_path(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _hardlink_tree(src_dir: Path, dst_dir: Path):
    if dst_dir.exists() or dst_dir.is_symlink():
        _rm_path(dst_dir)
    for root, _, files in os.walk(src_dir):
        root_path = Path(root)
        rel = root_path.relative_to(src_dir)
        target_root = dst_dir / rel
        target_root.mkdir(parents=True, exist_ok=True)
        for name in files:
            _link_or_copy_file(root_path / name, target_root / name)


def normalize_stage1_lora(output_dir: Path):
    src = output_dir / "pytorch_lora_weights.safetensors"
    if not src.exists():
        raise FileNotFoundError(f"missing lora weight: {src}")
    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    _link_or_copy_file(src, final_dir / "pytorch_lora_weights.safetensors")


def normalize_stage1_full(output_dir: Path):
    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    for name in [
        "unet",
        "text_encoder",
        "vae",
        "tokenizer",
        "scheduler",
        "feature_extractor",
        "safety_checker",
    ]:
        src = output_dir / name
        if not src.exists():
            continue
        if src.is_dir():
            _hardlink_tree(src, final_dir / name)
        else:
            _link_or_copy_file(src, final_dir / name)
    model_index = output_dir / "model_index.json"
    if model_index.exists():
        _link_or_copy_file(model_index, final_dir / "model_index.json")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, required=True, choices=["stage1_lora", "stage1_full"])
    p.add_argument("--output_dir", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.output_dir)
    if args.mode == "stage1_lora":
        normalize_stage1_lora(out)
    else:
        normalize_stage1_full(out)
    print(f"normalized: {args.mode} -> {out / 'final'}")


if __name__ == "__main__":
    main()
