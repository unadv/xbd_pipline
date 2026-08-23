#!/usr/bin/env python3
"""xBD 多类损伤 copy-paste 增强(OCA 的多类扩展)。

把真实损毁建筑实例(minor/major/destroyed,连同其真实 pre+post 外观与 label)从
**同一批训练图**里抠出,贴到宿主 pre/post 图对中,羽化混合,并同步更新 pre/post target。
目的:在不引入新标注数据的前提下,提升稀缺损伤类的实例多样性(in-distribution,d≈0)。

用法:
  build-bank  从 src_split/train 抠实例存到 bank.npz
  make-aug    用 bank 给 base_split/train 生成 N 张 copy-paste 图,产出新 split(train=real+cp,
              hold/test 直接软链真实集,保证评估不受污染)
"""
import argparse
import os
from pathlib import Path

import numpy as np
from skimage.io import imread, imsave
from scipy import ndimage

DAMAGE_NAMES = {1: "no", 2: "minor", 3: "major", 4: "destroyed"}


# ----------------------------- 实例库构建 -----------------------------
def build_bank(src_train, out_npz, classes=(2, 3, 4), min_area=80, max_area=20000, pad=6):
    img_dir = Path(src_train) / "images"
    tgt_dir = Path(src_train) / "targets"
    post_tgts = sorted(tgt_dir.glob("*_post_disaster_target.png"))
    insts = []
    for pt in post_tgts:
        stem = pt.name.replace("_post_disaster_target.png", "")
        post_t = imread(pt)
        pre_t = imread(tgt_dir / f"{stem}_pre_disaster_target.png")
        post_img = imread(img_dir / f"{stem}_post_disaster.png")
        pre_img = imread(img_dir / f"{stem}_pre_disaster.png")
        H, W = post_t.shape
        for c in classes:
            lab, n = ndimage.label(post_t == c)
            if n == 0:
                continue
            for sl in ndimage.find_objects(lab):
                ys, xs = sl
                y1, y2 = max(0, ys.start - pad), min(H, ys.stop + pad)
                x1, x2 = max(0, xs.start - pad), min(W, xs.stop + pad)
                comp = (lab[y1:y2, x1:x2] > 0)  # 仅该连通域
                # 该 bbox 内属于这个 class 的像素掩膜
                m = (post_t[y1:y2, x1:x2] == c) & comp
                area = int(m.sum())
                if area < min_area or area > max_area:
                    continue
                insts.append(dict(
                    cls=int(c),
                    pre=pre_img[y1:y2, x1:x2].copy(),
                    post=post_img[y1:y2, x1:x2].copy(),
                    mask=m.astype(np.uint8),
                    event=stem.split("_")[0],
                ))
    np.savez_compressed(out_npz, insts=np.array(insts, dtype=object))
    from collections import Counter
    cc = Counter(i["cls"] for i in insts)
    print(f"[bank] {len(insts)} instances -> {out_npz}")
    for c in classes:
        print(f"   class {c}({DAMAGE_NAMES[c]}): {cc.get(c,0)}")
    return insts


# ----------------------------- 贴图 -----------------------------
def _feather(mask, sigma=2.0):
    a = ndimage.gaussian_filter(mask.astype(np.float32), sigma=sigma)
    a = np.clip(a, 0, 1)
    return a[..., None]


def paste_one(pre_img, post_img, pre_t, post_t, inst, rng, near_zone=None, max_overlap=0.15):
    H, W = post_t.shape
    h, w = inst["mask"].shape
    if h >= H or w >= W:
        return False
    m = inst["mask"].astype(bool)
    cy, cx = h // 2, w // 2
    for _ in range(30):  # 落点偏向"已有建筑周边环带",避免水面/荒地
        if near_zone is not None:
            ys, xs = near_zone
            if len(ys) == 0:
                return False
            j = rng.integers(0, len(ys))
            y = int(np.clip(ys[j] - cy, 0, H - h))
            x = int(np.clip(xs[j] - cx, 0, W - w))
        else:
            y = rng.integers(0, H - h)
            x = rng.integers(0, W - w)
        region_pt = pre_t[y:y+h, x:x+w]
        # 落点处若压在已有建筑上过多则换位(贴在旁边而非覆盖)
        if (region_pt[m] > 0).mean() > max_overlap:
            continue
        alpha = _feather(inst["mask"])
        pre_img[y:y+h, x:x+w] = (alpha * inst["pre"] + (1 - alpha) * pre_img[y:y+h, x:x+w]).astype(np.uint8)
        post_img[y:y+h, x:x+w] = (alpha * inst["post"] + (1 - alpha) * post_img[y:y+h, x:x+w]).astype(np.uint8)
        pre_t[y:y+h, x:x+w][m] = 1
        post_t[y:y+h, x:x+w][m] = inst["cls"]
        return True
    return False


def make_aug(base_train, bank_npz, out_split, n_out, per_img=(3, 7),
             cls_weights=(0.45, 0.40, 0.15), seed=2026, montage=None):
    rng = np.random.default_rng(seed)
    insts = list(np.load(bank_npz, allow_pickle=True)["insts"])
    by_cls = {c: [i for i in insts if i["cls"] == c] for c in (2, 3, 4)}
    img_dir = Path(base_train) / "images"
    tgt_dir = Path(base_train) / "targets"
    all_hosts = sorted(tgt_dir.glob("*_post_disaster_target.png"))
    # 只用建筑量足够的宿主(避免水面/纯林地图)
    hosts = []
    for pt in all_hosts:
        stem = pt.name.replace("_post_disaster_target.png", "")
        bld = (imread(tgt_dir / f"{stem}_pre_disaster_target.png") > 0).sum()
        if bld >= 1500:
            hosts.append(pt)
    print(f"[hosts] {len(hosts)}/{len(all_hosts)} 宿主含足够建筑(>=1500px)")
    if not hosts:
        hosts = all_hosts

    out_img = Path(out_split) / "train" / "images"
    out_tgt = Path(out_split) / "train" / "targets"
    out_img.mkdir(parents=True, exist_ok=True)
    out_tgt.mkdir(parents=True, exist_ok=True)

    # 先把 base 的全部真实(全 917)原样拷入(软链省空间);宿主过滤只影响"贴在哪"
    n_real = 0
    for pt in all_hosts:
        stem = pt.name.replace("_post_disaster_target.png", "")
        for suf in ["_pre_disaster.png", "_post_disaster.png"]:
            _link(img_dir / f"{stem}{suf}", out_img / f"{stem}{suf}")
        for suf in ["_pre_disaster_target.png", "_post_disaster_target.png"]:
            _link(tgt_dir / f"{stem}{suf}", out_tgt / f"{stem}{suf}")
        n_real += 1

    montage_rows = []
    made = 0
    while made < n_out:
        pt = hosts[rng.integers(0, len(hosts))]
        stem = pt.name.replace("_post_disaster_target.png", "")
        pre_img = imread(img_dir / f"{stem}_pre_disaster.png").copy()
        post_img = imread(img_dir / f"{stem}_post_disaster.png").copy()
        pre_t = imread(tgt_dir / f"{stem}_pre_disaster_target.png").copy()
        post_t = imread(tgt_dir / f"{stem}_post_disaster_target.png").copy()

        # 已有建筑周边环带(膨胀15px 去掉建筑本体)= 合理落点区
        bld = pre_t > 0
        ring = ndimage.binary_dilation(bld, iterations=15) & ~bld
        ys, xs = np.nonzero(ring)
        near_zone = (ys, xs)

        k = int(rng.integers(per_img[0], per_img[1] + 1))
        n_pasted = 0
        for _ in range(k):
            c = rng.choice([2, 3, 4], p=cls_weights)
            pool = by_cls[c] or insts
            inst = pool[rng.integers(0, len(pool))]
            if paste_one(pre_img, post_img, pre_t, post_t, inst, rng, near_zone=near_zone):
                n_pasted += 1
        if n_pasted == 0:
            continue

        oname = f"{stem}_copypaste_{made:05d}"
        imsave(out_img / f"{oname}_pre_disaster.png", pre_img, check_contrast=False)
        imsave(out_img / f"{oname}_post_disaster.png", post_img, check_contrast=False)
        imsave(out_tgt / f"{oname}_pre_disaster_target.png", pre_t, check_contrast=False)
        imsave(out_tgt / f"{oname}_post_disaster_target.png", post_t, check_contrast=False)
        if montage is not None and len(montage_rows) < 4:
            montage_rows.append((pre_img, post_img, _colorize(post_t)))
        made += 1
        if made % 100 == 0:
            print(f"  made {made}/{n_out}")

    print(f"[make-aug] real={n_real} + copypaste={made} -> {out_split}/train")
    if montage is not None and montage_rows:
        _save_montage(montage_rows, montage)
        print(f"[montage] {montage}")


def _link(src, dst):
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        import shutil
        shutil.copy(src, dst)


_PALETTE = np.array([[0, 0, 0], [255, 255, 255], [0, 200, 0],
                     [255, 165, 0], [255, 0, 0], [128, 128, 128]], dtype=np.uint8)


def _colorize(t):
    t = t.copy()
    t[t == 255] = 5
    return _PALETTE[np.clip(t, 0, 5)]


def _save_montage(rows, path):
    cols = [np.concatenate(r, axis=1) for r in rows]
    img = np.concatenate(cols, axis=0)
    imsave(path, img, check_contrast=False)


# ----------------------------- CLI -----------------------------
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-bank")
    b.add_argument("--src-train", required=True)
    b.add_argument("--out", required=True)
    m = sub.add_parser("make-aug")
    m.add_argument("--base-train", required=True)
    m.add_argument("--bank", required=True)
    m.add_argument("--out-split", required=True)
    m.add_argument("--n", type=int, default=917)
    m.add_argument("--montage", default=None)
    a = ap.parse_args()
    if a.cmd == "build-bank":
        build_bank(a.src_train, a.out)
    else:
        make_aug(a.base_train, a.bank, a.out_split, a.n, montage=a.montage)


if __name__ == "__main__":
    main()
