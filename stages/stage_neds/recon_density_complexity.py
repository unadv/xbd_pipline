#!/usr/bin/env python3
"""分层侦察:每事件每张 pre 算 建筑密集度 + 背景复杂度,看能否支撑"密集×复杂"分层。"""
import numpy as np
from pathlib import Path
from PIL import Image
from scipy import ndimage

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
SRC = ROOT/"data_store/stage3/xview2_E1_real_only/train"
EVENTS = ["mexico-earthquake","palu-tsunami","santa-rosa-wildfire","hurricane-michael",
          "hurricane-florence","socal-fire"]
R = 512

def metrics(stem):
    pre = np.asarray(Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").resize((R,R),Image.BICUBIC)).astype(np.float32)
    tgt = np.asarray(Image.open(SRC/"targets"/f"{stem}_pre_disaster_target.png").convert("L").resize((R,R),Image.NEAREST))
    bld = tgt > 0
    frac = bld.mean()                                   # 建筑像素占比
    n = ndimage.label(bld)[0].max()                     # 楼栋数
    gray = pre.mean(2)
    lap = ndimage.laplace(gray)
    nonb = ~ndimage.binary_dilation(bld, iterations=3)  # 非建筑区
    cmplx = float(lap[nonb].var()) if nonb.sum()>100 else 0.0   # 背景纹理/边缘
    g,r,b = pre[...,1],pre[...,0],pre[...,2]
    veg = ((2*g-r-b) > 20)[nonb].mean() if nonb.sum()>100 else 0.0  # 植被占比
    return frac, n, cmplx, veg

print(f"{'event':22s} {'N':>4s} {'bld%med':>7s} {'n_bld_med':>9s} {'cmplx_med':>9s} {'veg%med':>7s}")
allstats={}
for ev in EVENTS:
    stems=sorted(p.name.replace("_post_disaster_target.png","") for p in (SRC/"targets").glob(f"{ev}_*_post_disaster_target.png"))
    rows=[metrics(s) for s in stems]
    a=np.array(rows)  # frac,n,cmplx,veg
    allstats[ev]=a
    print(f"{ev:22s} {len(stems):4d} {np.median(a[:,0])*100:7.2f} {np.median(a[:,1]):9.0f} {np.median(a[:,2]):9.1f} {np.median(a[:,3])*100:7.1f}")

# 用全局中位数当阈值,数每事件"密集且复杂"瓦片数
allf=np.concatenate([a[:,0] for a in allstats.values()])
allc=np.concatenate([a[:,2] for a in allstats.values()])
tf,tc=np.median(allf),np.median(allc)
print(f"\n全局阈值: 密集 bld%>{tf*100:.2f}, 复杂 cmplx>{tc:.1f}")
print(f"{'event':22s} {'密集':>5s} {'复杂':>5s} {'密集&复杂':>8s}")
for ev,a in allstats.items():
    dense=(a[:,0]>tf); cmplx=(a[:,2]>tc)
    print(f"{ev:22s} {dense.sum():5d} {cmplx.sum():5d} {(dense&cmplx).sum():8d}")
