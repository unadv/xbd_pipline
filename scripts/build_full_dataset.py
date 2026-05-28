import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_PROMPT = "high-resolution satellite image of urban buildings, rooftop structures, top-down nadir view, realistic texture"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source_root", type=str, required=True)
    p.add_argument("--output_root", type=str, default="data_store/full")
    p.add_argument("--link_mode", type=str, choices=["hardlink", "copy"], default="hardlink")
    p.add_argument("--default_prompt", type=str, default=DEFAULT_PROMPT)
    p.add_argument("--rebuild", action="store_true")
    return p.parse_args()


def reset_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def place_file(src: Path, dst: Path, link_mode: str):
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        if dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    if link_mode == "copy":
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def link_split_files(src_dir: Path, dst_dir: Path, pattern: str, link_mode: str):
    ensure_dir(dst_dir)
    files = sorted(src_dir.glob(pattern))
    for f in files:
        if f.is_file():
            place_file(f, dst_dir / f.name, link_mode)
    return len(files)


def copy_text(src: Path, dst: Path):
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)


def run_py(script_path: Path, args):
    cmd = [sys.executable, str(script_path)] + args
    subprocess.run(cmd, check=True)


def count_lines(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    source_root = Path(args.source_root).resolve()
    output_root = (project_root / args.output_root).resolve()

    if not (source_root / "train" / "images").exists():
        raise FileNotFoundError(f"missing source train images: {source_root / 'train' / 'images'}")
    if not (source_root / "test" / "images").exists():
        raise FileNotFoundError(f"missing source test images: {source_root / 'test' / 'images'}")

    if args.rebuild:
        reset_dir(output_root)
    else:
        ensure_dir(output_root)

    stage1_train_images = output_root / "stage1" / "train" / "images"
    stage1_test_images = output_root / "stage1" / "test" / "images"
    stage2_train_images = output_root / "stage2" / "train" / "images"
    stage2_train_masks = output_root / "stage2" / "train" / "masks"
    stage2_train_targets = output_root / "stage2" / "train" / "targets"
    stage2_test_images = output_root / "stage2" / "test" / "images"
    stage2_test_masks = output_root / "stage2" / "test" / "masks"
    stage2_test_targets = output_root / "stage2" / "test" / "targets"

    if args.rebuild:
        for p in [
            stage1_train_images,
            stage1_test_images,
            stage2_train_images,
            stage2_train_masks,
            stage2_train_targets,
            stage2_test_images,
            stage2_test_masks,
            stage2_test_targets,
        ]:
            reset_dir(p)
    else:
        for p in [
            stage1_train_images,
            stage1_test_images,
            stage2_train_images,
            stage2_train_masks,
            stage2_train_targets,
            stage2_test_images,
            stage2_test_masks,
            stage2_test_targets,
        ]:
            ensure_dir(p)

    s1_train = link_split_files(source_root / "train" / "images", stage1_train_images, "*.png", args.link_mode)
    s1_test = link_split_files(source_root / "test" / "images", stage1_test_images, "*.png", args.link_mode)

    s2_train_images = link_split_files(source_root / "train" / "images", stage2_train_images, "*.png", args.link_mode)
    s2_train_masks = link_split_files(source_root / "train" / "masks", stage2_train_masks, "*.png", args.link_mode)
    s2_train_targets = link_split_files(source_root / "train" / "targets", stage2_train_targets, "*.png", args.link_mode)
    s2_test_images = link_split_files(source_root / "test" / "images", stage2_test_images, "*.png", args.link_mode)
    s2_test_masks = link_split_files(source_root / "test" / "masks", stage2_test_masks, "*.png", args.link_mode)
    s2_test_targets = link_split_files(source_root / "test" / "targets", stage2_test_targets, "*.png", args.link_mode)

    copy_text(source_root / "train" / "image_list.txt", output_root / "stage2" / "train" / "image_list.txt")
    copy_text(source_root / "test" / "image_list.txt", output_root / "stage2" / "test" / "image_list.txt")

    build_stage1 = project_root / "scripts" / "build_stage1_metadata.py"
    build_stage2 = project_root / "scripts" / "build_stage2_metadata.py"
    validate = project_root / "scripts" / "validate_dataset.py"

    run_py(
        build_stage1,
        [
            "--data_root",
            str(output_root / "stage1" / "train"),
            "--output",
            str(output_root / "stage1" / "train" / "metadata.jsonl"),
            "--default_prompt",
            args.default_prompt,
        ],
    )
    run_py(
        build_stage1,
        [
            "--data_root",
            str(output_root / "stage1" / "test"),
            "--output",
            str(output_root / "stage1" / "test" / "metadata.jsonl"),
            "--default_prompt",
            args.default_prompt,
        ],
    )
    run_py(
        build_stage2,
        [
            "--data_root",
            str(output_root / "stage2" / "train"),
            "--output",
            str(output_root / "stage2" / "train" / "metadata.jsonl"),
            "--default_prompt",
            args.default_prompt,
        ],
    )
    run_py(
        build_stage2,
        [
            "--data_root",
            str(output_root / "stage2" / "test"),
            "--output",
            str(output_root / "stage2" / "test" / "metadata.jsonl"),
            "--default_prompt",
            args.default_prompt,
        ],
    )

    run_py(
        validate,
        [
            "--stage",
            "stage1",
            "--data_root",
            str(output_root / "stage1" / "train"),
            "--metadata_path",
            str(output_root / "stage1" / "train" / "metadata.jsonl"),
        ],
    )
    run_py(
        validate,
        [
            "--stage",
            "stage1",
            "--data_root",
            str(output_root / "stage1" / "test"),
            "--metadata_path",
            str(output_root / "stage1" / "test" / "metadata.jsonl"),
        ],
    )
    run_py(
        validate,
        [
            "--stage",
            "stage2",
            "--data_root",
            str(output_root / "stage2" / "train"),
            "--metadata_path",
            str(output_root / "stage2" / "train" / "metadata.jsonl"),
        ],
    )
    run_py(
        validate,
        [
            "--stage",
            "stage2",
            "--data_root",
            str(output_root / "stage2" / "test"),
            "--metadata_path",
            str(output_root / "stage2" / "test" / "metadata.jsonl"),
        ],
    )

    print("full dataset prepared")
    print(f"source_root={source_root}")
    print(f"output_root={output_root}")
    print(f"link_mode={args.link_mode}")
    print(f"stage1 train images={s1_train}")
    print(f"stage1 test images={s1_test}")
    print(
        "stage2 train images/masks/targets="
        f"{s2_train_images}/{s2_train_masks}/{s2_train_targets}"
    )
    print(
        "stage2 test images/masks/targets="
        f"{s2_test_images}/{s2_test_masks}/{s2_test_targets}"
    )
    print(
        "metadata lines stage1 train/test="
        f"{count_lines(output_root / 'stage1' / 'train' / 'metadata.jsonl')}/"
        f"{count_lines(output_root / 'stage1' / 'test' / 'metadata.jsonl')}"
    )
    print(
        "metadata lines stage2 train/test="
        f"{count_lines(output_root / 'stage2' / 'train' / 'metadata.jsonl')}/"
        f"{count_lines(output_root / 'stage2' / 'test' / 'metadata.jsonl')}"
    )


if __name__ == "__main__":
    main()
