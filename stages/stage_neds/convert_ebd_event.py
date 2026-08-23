#!/usr/bin/env python3
"""把 EBD 某事件(随机抽 N 对)转成 pipeline 格式(1024),并入源池。
用法: python convert_ebd_event.py <EVENT> <N>   (N=0 表示全部)
"""
import sys, random
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
EVENT = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 800
E = ROOT/f"data_store/EBD_ext/EBD/{EVENT}"
OUT = ROOT/"data_store/stage3/xview2_E1_real_only/train"
(OUT/"images").mkdir(parents=True, exist_ok=True); (OUT/"targets").mkdir(parents=True, exist_ok=True)

stems = sorted(p.name.replace("_pre_disaster.png","") for p in (E/"images").glob("*_pre_disaster.png"))
stems = [s for s in stems if all((E/"images"/f"{s}_{x}_disaster.png").exists() and (E/"masks"/f"{s}_{x}_disaster.png").exists() for x in ["pre","post"])]
random.Random(42).shuffle(stems)
if N > 0: stems = stems[:N]
print(f"{EVENT}: 转换 {len(stems)} 对", flush=True)

n = 0
for s in stems:
    for x in ["pre","post"]:
        Image.open(E/"images"/f"{s}_{x}_disaster.png").convert("RGB").resize((1024,1024),Image.BICUBIC).save(OUT/"images"/f"{s}_{x}_disaster.png")
    pre = np.asarray(Image.open(E/"masks"/f"{s}_pre_disaster.png").convert("L"))
    Image.fromarray((pre>0).astype(np.uint8)).resize((1024,1024),Image.NEAREST).save(OUT/"targets"/f"{s}_pre_disaster_target.png")
    post = np.asarray(Image.open(E/"masks"/f"{s}_post_disaster.png").convert("L")).astype(np.uint8)
    Image.fromarray(post).resize((1024,1024),Image.NEAREST).save(OUT/"targets"/f"{s}_post_disaster_target.png")
    n += 1
    if n % 200 == 0: print(f"  {n}/{len(stems)}", flush=True)
print(f"done. {n} 对 -> {OUT}", flush=True)
