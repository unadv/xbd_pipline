#!/usr/bin/env python3
"""Copy-paste 增强基线:从 k 张真实标注里抠"损毁建筑"贴到 pool 灾前图上合成灾后。
与 NeDS 生成合成(③④)完全同口径(同 pool、同 sample_mask、同输出格式),只是"后合成"
用传统 copy-paste 而非扩散生成 —— 用来对打"生成式合成 vs 非生成合成"。

用法: python gen_copypaste_synth.py <event> <k> <seed> <n_out>
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
SRC = ROOT/"data_store/stage3/xview2_E1_real_only/train"
EVENT = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 10
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
N_OUT = int(sys.argv[4]) if len(sys.argv) > 4 else 120
INTENSITY = [0.1, 0.3, 0.3, 0.3]        # 与 gen_neds 同:轻/重全毁为主
OUT = ROOT/f"data_store/stage3/fewshot/{EVENT}/synth_copypaste"
(OUT/"images").mkdir(parents=True, exist_ok=True)
(OUT/"targets").mkdir(parents=True, exist_ok=True)

# ---- 1) 从 k 张标注建"损毁建筑贴片库"(按等级 1..4) ----
KD = ROOT/f"data_store/stage3/fewshot/{EVENT}/k{K}_s{SEED}"
lib = {1: [], 2: [], 3: [], 4: []}
for tgt in sorted((KD/"targets").glob("*_post_disaster_target.png")):
    stem = tgt.name.replace("_post_disaster_target.png", "")
    post = np.asarray(Image.open(KD/"images"/f"{stem}_post_disaster.png").convert("RGB").resize((1024, 1024)))
    lab = np.asarray(Image.open(tgt).convert("L").resize((1024, 1024), Image.NEAREST))
    comp, n = ndimage.label(lab > 0)
    for c in range(1, n+1):
        m = comp == c
        v = lab[m]; v = v[(v >= 1) & (v <= 4)]
        if len(v) == 0:
            continue
        level = int(np.bincount(v).argmax())
        ys, xs = np.where(m)
        y0, y1, x0, x1 = ys.min(), ys.max()+1, xs.min(), xs.max()+1
        if (y1-y0) < 8 or (x1-x0) < 8:
            continue
        lib[level].append((post[y0:y1, x0:x1].copy(), m[y0:y1, x0:x1].copy()))
print(f"贴片库: " + " ".join(f"L{k}={len(v)}" for k, v in lib.items()), flush=True)


def pick(level, rng):
    order = [level, 2, 3, 4, 1]
    for L in order:
        if lib[L]:
            crops = lib[L]
            return crops[int(rng.integers(len(crops)))]
    return None


# ---- 2) 同 pool、同 sample_mask 合成 ----
stems = sorted(p.name.replace("_post_disaster_target.png", "")
               for p in (SRC/"targets").glob(f"{EVENT}_*_post_disaster_target.png"))
import random
random.Random(2026).shuffle(stems)
pool = stems[len(stems)//2:]
print(f"{EVENT}: pool={len(pool)}", flush=True)

made = 0; i = 0
while made < N_OUT:
    stem = pool[i % len(pool)]; i += 1
    pre_t = np.asarray(Image.open(SRC/"targets"/f"{stem}_pre_disaster_target.png").convert("L").resize((1024, 1024), Image.NEAREST))
    if (pre_t > 0).sum() == 0:
        continue
    pre_img = np.asarray(Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").resize((1024, 1024)))
    post_img = pre_img.copy()
    lab_out = np.zeros((1024, 1024), np.uint8)
    comp, n = ndimage.label(pre_t > 0)
    rng = np.random.default_rng(1000 + made)
    for c in range(1, n+1):
        m = comp == c
        level = int(rng.choice([1, 2, 3, 4], p=INTENSITY))
        lab_out[m] = level
        cr = pick(level, rng)
        if cr is None:
            continue
        crop, cmask = cr
        ys, xs = np.where(m); y0, y1, x0, x1 = ys.min(), ys.max()+1, xs.min(), xs.max()+1
        H, W = y1-y0, x1-x0
        crop_r = np.asarray(Image.fromarray(crop).resize((W, H)))
        cm_r = np.asarray(Image.fromarray((cmask*255).astype(np.uint8)).resize((W, H), Image.NEAREST)) > 127
        paste = m[y0:y1, x0:x1] & cm_r
        region = post_img[y0:y1, x0:x1]
        region[paste] = crop_r[paste]
        post_img[y0:y1, x0:x1] = region
    name = f"{stem}_cp{made:04d}"
    Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").save(OUT/"images"/f"{name}_pre_disaster.png")
    Image.fromarray(post_img).save(OUT/"images"/f"{name}_post_disaster.png")
    Image.open(SRC/"targets"/f"{stem}_pre_disaster_target.png").save(OUT/"targets"/f"{name}_pre_disaster_target.png")
    Image.fromarray(lab_out).save(OUT/"targets"/f"{name}_post_disaster_target.png")
    made += 1
    if made % 30 == 0:
        print(f"  {made}/{N_OUT}", flush=True)
print(f"done -> {OUT}", flush=True)
