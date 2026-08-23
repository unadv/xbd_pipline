#!/usr/bin/env python3
"""FLUX.2 VAE 对卫星影像重建质量测试(gating: 决定下游F1上限)。"""
import glob, torch, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig
ROOT=Path("/media/csudxy504/zl/xbd_pipeline_v4")
pipe=Flux2ImagePipeline.from_pretrained(torch_dtype=torch.bfloat16,device="cuda",model_configs=[
    ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B",origin_file_pattern="vae/diffusion_pytorch_model.safetensors")])
print("vae loaded",flush=True)
# 取含损毁的 xBD 瓦片
posts=sorted(glob.glob(str(ROOT/"data_store/stage3/xview2_E1_real_only/train/images/*_post_disaster.png")))
import random; random.Random(5).shuffle(posts); posts=posts[:60]
def psnr(a,b):
    m=np.mean((a.astype(float)-b.astype(float))**2); return 99 if m==0 else 10*np.log10(255**2/m)
ps=[]; montage_rows=[]
for i,p in enumerate(posts):
    im=Image.open(p).convert("RGB").resize((512,512))
    x=torch.from_numpy(np.asarray(im)).permute(2,0,1)[None].float()/127.5-1
    x=x.to("cuda",torch.bfloat16)
    with torch.no_grad():
        lat=pipe.vae.encode(x); rec=pipe.vae.decode(lat)
    rec=((rec[0].float().permute(1,2,0).clamp(-1,1).cpu().numpy()+1)*127.5).astype(np.uint8)
    orig=np.asarray(im)
    ps.append(psnr(orig,rec))
    if i<6: montage_rows.append((orig,rec))
    if (i+1)%20==0: print(f"  {i+1}/60 PSNR均={np.mean(ps):.2f}",flush=True)
print(f"\n=== FLUX.2 VAE 重建 PSNR: 均值 {np.mean(ps):.2f} dB, 最低 {np.min(ps):.2f} ===",flush=True)
# 蒙太奇: 原图 | 重建 | 中心200px放大(看小建筑)
Z=200; cv=Image.new("RGB",(4*256,len(montage_rows)*256+20),"white"); d=ImageDraw.Draw(cv)
for c,l in enumerate(["原图","重建","原图放大(中心)","重建放大"]): d.text((c*256+5,4),l,fill="black")
for r,(o,rc) in enumerate(montage_rows):
    oz=Image.fromarray(o[156:356,156:356]); rz=Image.fromarray(rc[156:356,156:356])
    for c,im2 in enumerate([Image.fromarray(o),Image.fromarray(rc),oz,rz]):
        cv.paste(im2.resize((256,256)),(c*256,20+r*256))
cv.save(ROOT/"outputs/flux2_vae_recon.png"); print("saved outputs/flux2_vae_recon.png",flush=True)
