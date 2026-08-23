#!/usr/bin/env python3
"""VAE 归因: 逐等级混淆矩阵(原图 vs 重建, 建筑区) + 扰动基线(JPEG/模糊)。"""
import sys, runpy, enum, io
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageFilter
ROOT=Path("/media/csudxy504/zl/xbd_pipeline_v4")
sys.path.insert(0,str(ROOT/"vendor/torchange")); sys.path.insert(0,str(ROOT))
if not hasattr(enum,"StrEnum"):
    class _S(str,enum.Enum): pass
    enum.StrEnum=_S
import ever as er, torchange.models.changeos, torchange.data.xView2
MEAN=np.asarray([0.485,0.456,0.406],np.float32); STD=np.asarray([0.229,0.224,0.225],np.float32)
er.registry.register_all()
model=er.builder.make_model(runpy.run_path(str(ROOT/"configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py"))["config"]["model"])
model.load_state_dict(torch.load(ROOT/"weights/changeos/changeos_r50_official_statedict.pth",map_location="cpu"),strict=True)
model.cuda().eval()
def norm(im): return ((np.asarray(im.convert("RGB").resize((512,512)),np.float32)/255.0-MEAN)/STD)
def predict(pre,post):
    x=torch.from_numpy(np.concatenate([norm(pre),norm(post)],2).transpose(2,0,1))[None].cuda().float()
    with torch.no_grad(): p=model(x)
    return (p["t1_semantic_prediction"][0,0]>0.5).cpu().numpy(), p["change_prediction"][0].argmax(0).cpu().numpy()
def jpeg(im,q=90):
    b=io.BytesIO(); im.convert("RGB").save(b,"JPEG",quality=q); b.seek(0); return Image.open(b)
SRC=ROOT/"data_store/stage3/xview2_E1_real_only/train/images"; REC=ROOT/"outputs/vae_recon_pairs"
stems=(REC/"stems.txt").read_text().split()
CM=np.zeros((5,5),int)   # 原图类(行) vs 重建类(列), 建筑区内
rec_agree=[]; jpg_agree=[]; blur_agree=[]
for st in stems:
    opre=Image.open(SRC/f"{st}_pre_disaster.png"); opost=Image.open(SRC/f"{st}_post_disaster.png")
    lo,do=predict(opre,opost)
    _,dr=predict(Image.open(REC/f"{st}_pre.png"),Image.open(REC/f"{st}_post.png"))
    _,dj=predict(jpeg(opre),jpeg(opost))
    _,db=predict(opre.filter(ImageFilter.GaussianBlur(0.5)),opost.filter(ImageFilter.GaussianBlur(0.5)))
    if lo.sum()==0: continue
    for a,b in zip(do[lo],dr[lo]): CM[a,b]+=1
    rec_agree.append(float((do[lo]==dr[lo]).mean()))
    jpg_agree.append(float((do[lo]==dj[lo]).mean()))
    blur_agree.append(float((do[lo]==db[lo]).mean()))
print("\n=== 建筑区一致率 ===")
print(f"VAE重建:   {np.mean(rec_agree)*100:.2f}%")
print(f"JPEG q90:  {np.mean(jpg_agree)*100:.2f}%  (下游自身敏感度基线)")
print(f"模糊σ0.5:   {np.mean(blur_agree)*100:.2f}%")
print("\n=== 逐等级混淆矩阵(行=原图预测, 列=重建预测, 建筑区; 类:0bg 1无损 2minor 3major 4destroyed)===")
lbl=["0bg","1none","2minor","3major","4dest"]
print("      "+"  ".join(f"{l:>7}" for l in lbl))
for i in range(5):
    row=CM[i]; tot=row.sum()
    print(f"{lbl[i]:>6}"+"  ".join(f"{v:>7}" for v in row)+f"   | 行和{tot}, 对角{row[i]/tot*100 if tot else 0:.1f}%")
# 翻转分析
off=CM.copy(); np.fill_diagonal(off,0); tot_off=off.sum()
adj=sum(off[i,j] for i in range(5) for j in range(5) if abs(i-j)==1)
cross=sum(off[i,j] for i in range(5) for j in range(5) if abs(i-j)>=2)
print(f"\n翻转总数 {tot_off}: 相邻等级 {adj}({adj/tot_off*100:.0f}%) | 跨级 {cross}({cross/tot_off*100:.0f}%)")
print(f"minor(2)->regular(1): {CM[2,1]} | regular(1)->minor(2): {CM[1,2]} | minor(2)被洗成非minor: {off[2].sum()}/{CM[2].sum()}")
