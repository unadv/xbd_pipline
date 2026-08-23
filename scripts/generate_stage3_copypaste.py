"""Generate copy-paste counterfactual post-disaster images for Stage3 (D1 baseline).

控制变量对照：复用反事实合成 (synthetic_counterfactual/manifest.jsonl) 已经决定的
"改造哪些建筑、改成什么等级、标签怎么变"，唯一区别是损毁外观的来源——
不调扩散模型生成，而是从【真实损毁建筑实例库】里抠一个【同等级】的真实损毁实例
贴到目标建筑的 footprint 上（IAug / Simple Copy-Paste 思想）。

产物与 synthetic_counterfactual 严格平行，可直接打包成 xview2_E3cp_real_plus_copypaste，
与 E3 在同一 ChangeOS、同一评估下公平对比。

参考：
  - Chen et al., "Adversarial Instance Augmentation for Building CD", TGRS 2021 (IAug)
  - Ghiasi et al., "Simple Copy-Paste ...", CVPR 2021
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.measure import label, regionprops

ROOT = Path(__file__).resolve().parents[1]

CLS_NO_DAMAGE, CLS_MINOR, CLS_MAJOR, CLS_DESTROYED = 1, 2, 3, 4
COLOR_TO_CLS = {
    (0, 0, 0): 0, (180, 169, 150): 1, (12, 185, 193): 2,
    (244, 137, 36): 3, (248, 90, 64): 4,
}
LEVELS = (CLS_MINOR, CLS_MAJOR, CLS_DESTROYED)


def load_target_mask(target_path: Path) -> np.ndarray:
    img = Image.open(target_path)
    if img.mode == "L":
        return np.array(img, dtype=np.uint8)
    arr = np.array(img.convert("RGB"), dtype=np.uint8)
    out = np.zeros(arr.shape[:2], dtype=np.uint8)
    for color, cls in COLOR_TO_CLS.items():
        out[np.all(arr == np.array(color), axis=2)] = cls
    return out


def find_post_and_target(split: str, image_id: str):
    """返回 (真实灾后图路径, post target 路径)。"""
    root = ROOT / "data_store/stage2/raw" / split
    post = root / "images" / f"{image_id}_post_disaster.png"
    t1 = root / "targets" / f"{image_id}_post_disaster_target.png"
    t2 = root / "masks" / f"{image_id}_post_disaster_rgb.png"
    tgt = t1 if t1.exists() else (t2 if t2.exists() else None)
    return (post if post.exists() else None), tgt


def build_instance_bank(max_per_level: int, scan_images: int, min_area: int, rng):
    """从真实灾后图抠损毁建筑实例 (patch_rgb, cc_mask_in_bbox)，按等级存库（蓄水池采样）。"""
    bank = {lv: [] for lv in LEVELS}
    seen = {lv: 0 for lv in LEVELS}
    images = []
    for split in ("xbd_train", "xbd_tier3"):
        root = ROOT / "data_store/stage2/raw" / split
        for pre in sorted((root / "images").glob("*_pre_disaster.png")):
            images.append((split, pre.stem.replace("_pre_disaster", "")))
    rng.shuffle(images)
    if scan_images > 0:
        images = images[:scan_images]

    for split, image_id in images:
        post_path, tgt_path = find_post_and_target(split, image_id)
        if post_path is None or tgt_path is None:
            continue
        if all(len(bank[lv]) >= max_per_level for lv in LEVELS):
            break
        target = load_target_mask(tgt_path)
        post = None
        for lv in LEVELS:
            labeled = label(target == lv)
            for r in regionprops(labeled):
                if r.area < min_area:
                    continue
                seen[lv] += 1
                # 蓄水池采样：库满后以递减概率替换，保证均匀采样
                if len(bank[lv]) < max_per_level:
                    keep_idx = len(bank[lv])
                else:
                    j = rng.randint(0, seen[lv] - 1)
                    keep_idx = j if j < max_per_level else None
                if keep_idx is None:
                    continue
                if post is None:
                    post = np.array(Image.open(post_path).convert("RGB"))
                minr, minc, maxr, maxc = r.bbox
                patch = post[minr:maxr, minc:maxc].copy()
                ccm = (labeled[minr:maxr, minc:maxc] == r.label)
                item = (patch, ccm)
                if keep_idx < len(bank[lv]):
                    bank[lv][keep_idx] = item
                else:
                    bank[lv].append(item)
    print("instance bank: " + ", ".join(f"{n}={len(bank[lv])}" for lv, n in
                                         zip(LEVELS, ("minor", "major", "destroyed"))), flush=True)
    return bank


def paste_one(dst: np.ndarray, cc_mask: np.ndarray, src_patch: np.ndarray, src_mask: np.ndarray):
    """把真实损毁实例纹理贴到目标建筑 footprint(cc_mask) 上。"""
    ys, xs = np.where(cc_mask)
    if ys.size == 0:
        return
    minr, maxr, minc, maxc = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = maxr - minr, maxc - minc
    src_img = Image.fromarray(src_patch).resize((w, h), Image.LANCZOS)
    src_rs = np.array(src_img)
    cc_local = cc_mask[minr:maxr, minc:maxc]
    dst[minr:maxr, minc:maxc][cc_local] = src_rs[cc_local]


def changed_regions(modified: np.ndarray, original: np.ndarray):
    """返回 [(level, cc_mask)]：被反事实改造的连通域（完好 1 -> 损毁 2/3/4）。"""
    out = []
    for lv in LEVELS:
        m = (modified == lv) & (original == 1)
        if m.sum() == 0:
            continue
        labeled = label(m)
        for r in regionprops(labeled):
            out.append((lv, labeled == r.label))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cf_manifest", default="data_store/stage3/synthetic_counterfactual/manifest.jsonl")
    ap.add_argument("--output_root", default="data_store/stage3/copypaste_counterfactual")
    ap.add_argument("--max_per_level", type=int, default=2000)
    ap.add_argument("--bank_scan_images", type=int, default=2500)
    ap.add_argument("--min_area", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max_images", type=int, default=0, help="0=all; >0 smoke")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_root = ROOT / args.output_root
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_out = out_root / "manifest.jsonl"

    print("building real-damage instance bank...", flush=True)
    bank = build_instance_bank(args.max_per_level, args.bank_scan_images, args.min_area, rng)
    if any(len(bank[lv]) == 0 for lv in LEVELS):
        raise RuntimeError(f"empty bank for some level: {[(lv, len(bank[lv])) for lv in LEVELS]}")

    records = [json.loads(l) for l in (ROOT / args.cf_manifest).read_text().splitlines() if l.strip()]
    if args.max_images > 0:
        records = records[:args.max_images]
    print(f"counterfactual records to mirror: {len(records)}", flush=True)

    done = set()
    if args.resume and manifest_out.exists():
        done = {json.loads(l)["image_id"] for l in manifest_out.read_text().splitlines() if l.strip()}
    fp = manifest_out.open("a" if args.resume else "w")

    ok = skip = 0
    for i, r in enumerate(records):
        if r["image_id"] in done:
            continue
        try:
            pre = np.array(Image.open(ROOT / r["pre_path"]).convert("RGB"))
            modified = load_target_mask(ROOT / r["modified_target_path"])
            original = load_target_mask(ROOT / r["original_target_path"])
            regions = changed_regions(modified, original)
            if not regions:
                skip += 1
                continue
            cp_post = pre.copy()
            n_pasted = 0
            for lv, cc in regions:
                src_patch, src_mask = bank[lv][rng.randrange(len(bank[lv]))]
                paste_one(cp_post, cc, src_patch, src_mask)
                n_pasted += 1

            split = r["split"]
            img_dir = out_root / split / "images"
            tgt_dir = out_root / split / "targets"
            img_dir.mkdir(parents=True, exist_ok=True)
            tgt_dir.mkdir(parents=True, exist_ok=True)
            post_out = img_dir / f"{r['image_id']}_post_disaster.png"
            tgt_out = tgt_dir / f"{r['image_id']}_post_disaster_target.png"
            Image.fromarray(cp_post).save(post_out)
            # 标签与反事实完全一致，直接复用 modified_target
            Image.fromarray(modified).save(tgt_out)

            fp.write(json.dumps({
                "split": split,
                "image_id": r["image_id"],
                "pre_path": r["pre_path"],
                "copypaste_post_path": str(post_out.relative_to(ROOT)),
                "modified_target_path": str(tgt_out.relative_to(ROOT)),
                "original_target_path": r["original_target_path"],
                "n_pasted": n_pasted,
            }) + "\n")
            fp.flush()
            ok += 1
        except Exception as exc:
            print(f"[err] {r.get('image_id')}: {exc}", flush=True)
            skip += 1
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(records)} ok={ok} skip={skip}", flush=True)
    fp.close()
    print(f"done. ok={ok} skip={skip}  manifest -> {manifest_out}", flush=True)


if __name__ == "__main__":
    main()
