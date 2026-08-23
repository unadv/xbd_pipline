#!/usr/bin/env python3
"""经典数据增强基线:对 k 张真实标注做几何(翻转/旋转90)+光度(亮度/对比度/色彩)增广,
生成 N 张增广副本。与 copy-paste / NeDS 合成同口径(同输出格式、同 N),用来对打
"经典增强 vs 合成增强"。注意:经典增强只能变换那 k 个真实场景,无法像合成那样借助
未标注的 pool 灾前图造出新场景——这正是"合成为何更强"的公平对照。

用法: python gen_classical_aug.py <event> <k> <seed> <n_out>
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
EVENT = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 10
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
N_OUT = int(sys.argv[4]) if len(sys.argv) > 4 else 120
OUT = ROOT/f"data_store/stage3/fewshot/{EVENT}/synth_classical"
(OUT/"images").mkdir(parents=True, exist_ok=True)
(OUT/"targets").mkdir(parents=True, exist_ok=True)

KD = ROOT/f"data_store/stage3/fewshot/{EVENT}/k{K}_s{SEED}"
tiles = []
for tgt in sorted((KD/"targets").glob("*_post_disaster_target.png")):
    stem = tgt.name.replace("_post_disaster_target.png", "")
    tiles.append((
        KD/"images"/f"{stem}_pre_disaster.png",
        KD/"images"/f"{stem}_post_disaster.png",
        KD/"targets"/f"{stem}_pre_disaster_target.png",
        tgt, stem))
print(f"{EVENT}: k={len(tiles)} 张真实 → 增广 {N_OUT} 张", flush=True)

rng = np.random.default_rng(2026)


def geom(img, fh, fv, rot, resample):
    if fh: img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if fv: img = img.transpose(Image.FLIP_TOP_BOTTOM)
    if rot: img = img.rotate(90*rot, resample=resample, expand=False)
    return img


def photo(img, b, c, s):
    img = ImageEnhance.Brightness(img).enhance(b)
    img = ImageEnhance.Contrast(img).enhance(c)
    img = ImageEnhance.Color(img).enhance(s)
    return img


made = 0
while made < N_OUT:
    pre_p, post_p, pretgt_p, posttgt_p, stem = tiles[made % len(tiles)]
    fh, fv = bool(rng.integers(2)), bool(rng.integers(2))
    rot = int(rng.integers(4))
    b, c, s = (float(rng.uniform(0.75, 1.25)) for _ in range(3))
    pre = photo(geom(Image.open(pre_p).convert("RGB"), fh, fv, rot, Image.BICUBIC), b, c, s)
    post = photo(geom(Image.open(post_p).convert("RGB"), fh, fv, rot, Image.BICUBIC), b, c, s)
    pretgt = geom(Image.open(pretgt_p).convert("L"), fh, fv, rot, Image.NEAREST)
    posttgt = geom(Image.open(posttgt_p).convert("L"), fh, fv, rot, Image.NEAREST)
    name = f"{stem}_ca{made:04d}"
    pre.save(OUT/"images"/f"{name}_pre_disaster.png")
    post.save(OUT/"images"/f"{name}_post_disaster.png")
    pretgt.save(OUT/"targets"/f"{name}_pre_disaster_target.png")
    posttgt.save(OUT/"targets"/f"{name}_post_disaster_target.png")
    made += 1
    if made % 30 == 0:
        print(f"  {made}/{N_OUT}", flush=True)
print(f"done -> {OUT}", flush=True)
