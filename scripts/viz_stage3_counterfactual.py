"""Stage3 反事实合成数据可视化：灾前 | 合成灾后 | 圈出被改造的建筑（按损毁等级配色）。

被改造建筑 = modified_target 为损毁(2/3/4) 且 original_target 为完好(1) 的连通域。
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from skimage.io import imread
from skimage import measure

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data_store/stage3/synthetic_counterfactual/manifest.jsonl"
OUT = ROOT / "docs/assets/stage3"
OUT.mkdir(parents=True, exist_ok=True)

LEVEL = {2: ("minor", "#33dd33"), 3: ("major", "#ff9900"), 4: ("destroyed", "#ff2222")}


def load_records():
    recs = []
    for line in MANIFEST.read_text().splitlines():
        if line.strip():
            recs.append(json.loads(line))
    return recs


def _t(a):
    """统一损毁标签为单通道索引图。"""
    return a[..., 0] if a.ndim == 3 else a


def changed_mask(modified, original):
    """返回 {level: bool_mask}，仅取 完好(1)->损毁(2/3/4) 的反事实改造区域。"""
    out = {}
    for lv in (2, 3, 4):
        m = (modified == lv) & (original == 1)
        if m.sum() > 0:
            out[lv] = m
    return out


def pick_samples(recs, k=6):
    """挑选改造明显、尽量跨灾害类型、含 destroyed 的样本。"""
    scored = []
    for r in recs:
        try:
            mod = _t(imread(ROOT / r["modified_target_path"]))
            org = _t(imread(ROOT / r["original_target_path"]))
        except Exception:
            continue
        cm = changed_mask(mod, org)
        if not cm:
            continue
        total = sum(int(m.sum()) for m in cm.values())
        has_dest = 4 in cm
        disaster = r["image_id"].rsplit("_", 1)[0]
        scored.append((has_dest, total, disaster, r, cm))
    # 按 是否含destroyed、改造面积 排序
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    picked, seen = [], set()
    for has_dest, total, disaster, r, cm in scored:
        if disaster in seen:
            continue
        seen.add(disaster)
        picked.append((r, cm))
        if len(picked) >= k:
            break
    return picked


def draw(picked):
    n = len(picked)
    fig, axes = plt.subplots(n, 3, figsize=(13, 4.3 * n))
    if n == 1:
        axes = axes[None, :]
    for i, (r, cm) in enumerate(picked):
        pre = imread(ROOT / r["pre_path"])[:, :, :3]
        post = imread(ROOT / r["synthetic_post_path"])[:, :, :3]
        disaster = r["image_id"]

        axes[i, 0].imshow(pre); axes[i, 0].set_title(f"{disaster}\npre-disaster (real)", fontsize=9)
        axes[i, 1].imshow(post); axes[i, 1].set_title("synthetic post-disaster", fontsize=9)
        axes[i, 2].imshow(post); axes[i, 2].set_title("changed buildings (counterfactual)", fontsize=9)

        for lv, m in cm.items():
            color = LEVEL[lv][1]
            for contour in measure.find_contours(m.astype(float), 0.5):
                axes[i, 2].plot(contour[:, 1], contour[:, 0], color=color, linewidth=1.8)
        for ax in axes[i]:
            ax.axis("off")

    handles = [Patch(edgecolor=c, facecolor="none", linewidth=2, label=name)
               for _, (name, c) in sorted(LEVEL.items())]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=11, frameon=False)
    fig.suptitle("Stage3 Counterfactual Synthesis: pre vs. synthetic post (changed buildings outlined)",
                 fontsize=13, y=0.997)
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    out = OUT / "counterfactual_examples.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved: {out}  ({n} samples)")


def draw_zoom(picked):
    """对每个样本，裁剪一个最大的改造建筑放大对比 pre vs synthetic post。"""
    rows = []
    for r, cm in picked:
        lv = max(cm, key=lambda k: cm[k].sum())
        m = cm[lv]
        props = max(measure.regionprops(measure.label(m)), key=lambda p: p.area)
        y0, x0, y1, x1 = props.bbox
        pad = 40
        y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
        y1, x1 = y1 + pad, x1 + pad
        rows.append((r, lv, (y0, x0, y1, x1)))
        if len(rows) >= 5:
            break
    n = len(rows)
    fig, axes = plt.subplots(n, 2, figsize=(7, 3.5 * n))
    if n == 1:
        axes = axes[None, :]
    for i, (r, lv, (y0, x0, y1, x1)) in enumerate(rows):
        pre = imread(ROOT / r["pre_path"])[:, :, :3][y0:y1, x0:x1]
        post = imread(ROOT / r["synthetic_post_path"])[:, :, :3][y0:y1, x0:x1]
        name, color = LEVEL[lv]
        axes[i, 0].imshow(pre); axes[i, 0].set_title("pre (real)", fontsize=9)
        axes[i, 1].imshow(post)
        axes[i, 1].set_title(f"synthetic post → {name}", fontsize=9, color=color)
        for ax in axes[i]:
            ax.axis("off")
            for s in ax.spines.values():
                s.set_visible(False)
    fig.suptitle("Stage3 Counterfactual: zoom on a converted building", fontsize=12, y=0.999)
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    out = OUT / "counterfactual_zoom.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved: {out}  ({n} samples)")


if __name__ == "__main__":
    recs = load_records()
    print(f"manifest records: {len(recs)}")
    picked = pick_samples(recs, k=6)
    print(f"picked {len(picked)} samples: " + ", ".join(p[0]['image_id'] for p in picked))
    draw(picked)
    draw_zoom(picked)
