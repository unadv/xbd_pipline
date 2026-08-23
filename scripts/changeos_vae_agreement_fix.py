#!/usr/bin/env python3
import sys, runpy, enum
from pathlib import Path
import numpy as np, torch
from PIL import Image
ROOT=Path("/media/csudxy504/zl/xbd_pipeline_v4")
sys.path.insert(0,str(ROOT/"vendor/torchange")); sys.path.insert(0,str(ROOT))
if not hasattr(enum,"StrEnum"):
    class _S(str,enum.Enum): pass
    enum.StrEnum=_S
import ever as er, torchange.models.changeos, torchange.data.xView2
MEAN=np.asarray([0.485,0.456,0.406],np.float32); STD=np.asarray([0.229,0.224,0.225],np.float32)
er.registry.register_all()
model=er.builder.make_model(runpy.run_path(str(ROOT/"configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py"))["config"]["model"])
sd=torch.load(ROOT/"weights/changeos/changeos_r50_official_statedict.pth",map_location="cpu")
model.load_state_dict(sd,strict=True); model.cuda().eval()
def norm(im): return ((np.asarray(im.convert("RGB").resize((512,512)),np.float32)/255.0-MEAN)/STD)
def predict(pre,post):
    x=torch.from_numpy(np.concatenate([norm(pre),norm(post)],2).transpose(2,0,1))[None].cuda().float()
    with torch.no_grad(): p=model(x)
    return (p["t1_semantic_prediction"][0,0]>0.5).cpu().numpy(), p["change_prediction"][0].argmax(0).cpu().numpy()
SRCimg=ROOT/"data_store/stage3/xview2_E1_real_only/train/images"; REC=ROOT/"outputs/vae_recon_pairs"
stems=(REC/"stems.txt").read_text().split()
allpx=[]; bldpx=[]; bldfrac=[]; tp=fp=fn=0
for st in stems:
    lo,do=predict(Image.open(SRCimg/f"{st}_pre_disaster.png"),Image.open(SRCimg/f"{st}_post_disaster.png"))
    lr,dr=predict(Image.open(REC/f"{st}_pre.png"),Image.open(REC/f"{st}_post.png"))
    allpx.append(float((do==dr).mean()))
    bldfrac.append(float(lo.mean()))
    if lo.sum()>0: bldpx.append(float((do[lo]==dr[lo]).mean()))
    od=(do>=2)&lo; rd=(dr>=2)&lr
    tp+=int((od&rd).sum()); fp+=int((~od&rd).sum()); fn+=int((od&~rd).sum())
prec=tp/(tp+fp) if tp+fp else 0; rec=tp/(tp+fn) if tp+fn else 0; f1=2*prec*rec/(prec+rec) if prec+rec else 0
print(f"\n建筑像素平均占比: {np.mean(bldfrac)*100:.1f}%  (若≈100%则说明lo全判建筑=bug)")
print(f"全图损毁类一致率:   {np.mean(allpx)*100:.4f}%")
print(f"建筑区损毁类一致率: {np.mean(bldpx)*100:.4f}%")
print(f"二值损毁一致 F1:    {f1:.4f} (P={prec:.3f} R={rec:.3f})")
