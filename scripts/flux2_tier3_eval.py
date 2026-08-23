#!/usr/bin/env python3
"""tier3 训练评测(对齐 NeDS Table 1 + 加 LPIPS):
 - LPIPS(生成 vs 真实post, 配对, 主判据, 追收敛)  [NeDS没用, 我加的]
 - FID / IS / KID (torch-fidelity, NeDS Table 1 同口径)
 - train loss (tensorboard)
在 inpainting env 跑。注意: 留出仅100张, Inception类指标绝对值不可直接对标NeDS(样本少), 仅供跨checkpoint相对比较。"""
import glob, csv, re
from pathlib import Path
import numpy as np, torch
ROOT=Path("/media/csudxy504/zl/xbd_pipeline_v4")
EVAL=ROOT/"outputs/flux2_tier3_eval"; ED=ROOT/"data_store/flux2_tier3_eval"
TB=ROOT/"models/train/flux2_tier3/tensorboard_log"
REAL=str(ED/"real_post")
rows=list(csv.DictReader(open(ED/"metadata_eval.csv")))
real={r["stem"]:ED/r["real_post"] for r in rows}
def stepnum(n): m=re.search(r'(\d+)',n); return int(m.group(1)) if m else 0
names=sorted([p.name for p in EVAL.iterdir() if p.is_dir()], key=lambda n:(n!="baseline",stepnum(n)))

# --- LPIPS (配对, 主判据) ---
import lpips
from PIL import Image
lp=lpips.LPIPS(net='alex').cuda().eval()
def to_t(p):
    a=np.asarray(Image.open(p).convert("RGB").resize((256,256))).astype(np.float32)/127.5-1
    return torch.from_numpy(a).permute(2,0,1)[None].cuda()
LPI={}
for nm in names:
    gens=list((EVAL/nm).glob("*.png"))
    if len(gens)<5: continue
    v=[lp(to_t(g),to_t(real[g.stem])).item() for g in gens if g.stem in real and Path(real[g.stem]).exists()]
    LPI[nm]=float(np.mean(v)) if v else None
    print(f"LPIPS {nm}: {LPI[nm]:.4f} (n={len(v)})",flush=True)

# --- FID / IS / KID (torch-fidelity, NeDS口径) ---
import torch_fidelity
FID,ISC,KID={},{},{}
for nm in names:
    d=EVAL/nm
    if len(list(d.glob("*.png")))<10: continue
    try:
        m=torch_fidelity.calculate_metrics(input1=str(d),input2=REAL,cuda=True,
            fid=True,isc=True,kid=True,kid_subset_size=min(100,len(list(d.glob('*.png')))),
            verbose=False)
        FID[nm]=m['frechet_inception_distance']; ISC[nm]=m['inception_score_mean']; KID[nm]=m['kernel_inception_distance_mean']
        print(f"{nm}: FID={FID[nm]:.2f} IS={ISC[nm]:.2f} KID={KID[nm]:.4f}",flush=True)
    except Exception as e: print(f"{nm} fidelity失败:",e)

# --- loss ---
ls,lv=[],[]
try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    evs=glob.glob(str(TB/"**/events*"),recursive=True)
    if evs:
        ea=EventAccumulator(evs[0]);ea.Reload();t=[x for x in ea.Tags().get("scalars",[]) if "loss" in x.lower()]
        if t:
            for s in ea.Scalars(t[0]): ls.append(s.step);lv.append(s.value)
except Exception as e: print("loss skip",e)

# --- 画 5 联图 ---
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
def xs(d): return [stepnum(n) if n!="baseline" else 0 for n in d]
fig,ax=plt.subplots(1,5,figsize=(26,4.6))
panels=[("LPIPS(vs real post) ↓ 主判据",LPI,"#c0392b","o"),("FID ↓",FID,"#2980b9","s"),
        ("KID ↓",KID,"#8e44ad","^"),("IS ↑",ISC,"#27ae60","D")]
for i,(title,dd,col,mk) in enumerate(panels):
    if dd:
        x=xs(dd); ax[i].plot(x,list(dd.values()),mk+"-",color=col)
        for xi,(n,v) in zip(x,dd.items()): ax[i].annotate(f"{v:.3g}",(xi,v),fontsize=7,xytext=(0,6),textcoords="offset points",ha="center")
    ax[i].set_title(title); ax[i].set_xlabel("step"); ax[i].grid(alpha=.3)
if lv:
    ax[4].plot(ls,lv,lw=.5,alpha=.4); k=max(1,len(lv)//60); sm=np.convolve(lv,np.ones(k)/k,'valid'); ax[4].plot(ls[:len(sm)],sm,"r",lw=2)
ax[4].set_title("train loss"); ax[4].set_xlabel("step"); ax[4].grid(alpha=.3)
plt.tight_layout(); plt.savefig(EVAL/"convergence.png",dpi=120); print("saved",EVAL/"convergence.png")

print("\n===摘要 (step: LPIPS↓ FID↓ KID↓ IS↑)===")
for n in names:
    if n in LPI: print(f"  {n}: LPIPS={LPI[n]:.4f} FID={FID.get(n,0):.2f} KID={KID.get(n,0):.4f} IS={ISC.get(n,0):.2f}")
print("\n注: 留出100张, FID/IS/KID绝对值仅供跨checkpoint相对比较, 不可直接对标NeDS全集数值")
