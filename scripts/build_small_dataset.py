import argparse
import random
import shutil
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Build small dataset for stage1/stage2")
    p.add_argument(
        "--source_root",
        type=str,
        default="../data_store",
    )
    p.add_argument("--output_root", type=str, default="data_store/small")
    p.add_argument("--stage1_train_images", type=int, default=1000)
    p.add_argument("--stage1_test_images", type=int, default=200)
    p.add_argument("--stage2_train_pairs", type=int, default=1000)
    p.add_argument("--stage2_test_pairs", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def reset_dir(path: Path):
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
        for _ in range(10):
            if not path.exists():
                break
            time.sleep(0.2)
            shutil.rmtree(path, ignore_errors=True)
        if path.exists():
            raise RuntimeError(f"failed to reset directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def copy_file(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def read_nonempty_lines(path: Path):
    return [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def resolve_mask(mask_dir: Path, post_name: str, pre_name: str):
    post_stem = Path(post_name).stem
    pre_stem = Path(pre_name).stem
    candidates = [
        f"{post_stem}_rgb.png",
        f"{post_stem}.png",
        f"{pre_stem}.png",
        f"{pre_stem}_rgb.png",
    ]
    for c in candidates:
        p = mask_dir / c
        if p.exists():
            return p
    return None


def sample_without_replacement(rng: random.Random, items, k: int):
    if k > len(items):
        raise ValueError(f"requested {k} but only {len(items)} available")
    return rng.sample(items, k)


def build_stage1_split(source_root: Path, output_root: Path, split: str, n_images: int, rng: random.Random):
    src_images = source_root / split / "images"
    dst_images = output_root / "stage1" / split / "images"
    reset_dir(dst_images)
    all_images = sorted([p for p in src_images.glob("*.png") if p.is_file()])
    selected = sample_without_replacement(rng, all_images, n_images)
    for img in selected:
        copy_file(img, dst_images / img.name)
    return len(selected)


def build_stage2_split(source_root: Path, output_root: Path, split: str, n_pairs: int, rng: random.Random):
    src_split = source_root / split
    src_images = src_split / "images"
    src_masks = src_split / "masks"
    src_targets = src_split / "targets"
    src_list = src_split / "image_list.txt"

    dst_split = output_root / "stage2" / split
    dst_images = dst_split / "images"
    dst_masks = dst_split / "masks"
    dst_targets = dst_split / "targets"
    reset_dir(dst_images)
    reset_dir(dst_masks)
    reset_dir(dst_targets)
    ensure_dir(dst_split)

    post_names = read_nonempty_lines(src_list)
    selected_posts = sample_without_replacement(rng, post_names, n_pairs)
    selected_posts_sorted = sorted(selected_posts)

    copied_images = 0
    copied_masks = 0
    copied_targets = 0
    missing = []

    for post_name in selected_posts_sorted:
        post_path = src_images / post_name
        pre_name = post_name.replace("_post_disaster.png", "_pre_disaster.png")
        pre_path = src_images / pre_name
        mask_path = resolve_mask(src_masks, post_name, pre_name)
        target_path = src_targets / f"{Path(post_name).stem}_target.png"

        if not post_path.exists() or not pre_path.exists() or mask_path is None or not target_path.exists():
            missing.append(post_name)
            continue

        copy_file(post_path, dst_images / post_path.name)
        copy_file(pre_path, dst_images / pre_path.name)
        copy_file(mask_path, dst_masks / mask_path.name)
        copy_file(target_path, dst_targets / target_path.name)
        copied_images += 2
        copied_masks += 1
        copied_targets += 1

    if missing:
        raise RuntimeError(f"{split} has missing pair files: {len(missing)}")

    (dst_split / "image_list.txt").write_text("\n".join(selected_posts_sorted) + "\n", encoding="utf-8")

    return {
        "pairs": len(selected_posts_sorted),
        "images": copied_images,
        "masks": copied_masks,
        "targets": copied_targets,
        "missing": len(missing),
    }


def main():
    args = parse_args()
    source_root = Path(args.source_root).resolve()
    output_root = Path(args.output_root).resolve()
    if not source_root.exists():
        raise FileNotFoundError(f"source_root not found: {source_root}")

    reset_dir(output_root / "stage1" / "train")
    reset_dir(output_root / "stage1" / "test")
    reset_dir(output_root / "stage2" / "train")
    reset_dir(output_root / "stage2" / "test")

    rng = random.Random(args.seed)

    s1_train = build_stage1_split(source_root, output_root, "train", args.stage1_train_images, rng)
    s1_test = build_stage1_split(source_root, output_root, "test", args.stage1_test_images, rng)
    s2_train = build_stage2_split(source_root, output_root, "train", args.stage2_train_pairs, rng)
    s2_test = build_stage2_split(source_root, output_root, "test", args.stage2_test_pairs, rng)

    print(f"source_root={source_root}")
    print(f"output_root={output_root}")
    print(f"seed={args.seed}")
    print(f"stage1 train images={s1_train}")
    print(f"stage1 test images={s1_test}")
    print(f"stage2 train pairs={s2_train['pairs']} images={s2_train['images']} masks={s2_train['masks']} targets={s2_train['targets']} missing={s2_train['missing']}")
    print(f"stage2 test pairs={s2_test['pairs']} images={s2_test['images']} masks={s2_test['masks']} targets={s2_test['targets']} missing={s2_test['missing']}")


if __name__ == "__main__":
    main()
