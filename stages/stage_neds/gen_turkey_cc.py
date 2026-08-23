#!/usr/bin/env python3
"""土耳其:frozen vs 适配(r2)vs 适配+色彩对齐,出干净对比图。"""
import sys, random
from pathlib import Path
import numpy as np, torch
from PIL import Image
from scipy import ndimage
sys.path.insert(0, "/media/csudxy504/zl/xbd_pipeline_v4/stages/stage_neds/_official")
from diffusers import DiffusionPipeline
from neds_diffusers import NeDS
from peft import LoraConfig, inject_adapter_in_model

ROOT=Path("/media/csudxy504/zl/xbd_pipeline_v4")
SRC=ROOT/"data_store/stage3/xview2_E1_real_only/train"
EV="EARTHQUAKE-TURKEY"; LORA=ROOT/"output/neds_lora/EARTHQUAKE-TURKEY_k10_s0_both_r2"; R=512; N=5
dt=torch.float32
def load(stem,kind): return Image.open(SRC/"images"/f"{stem}_{kind}_disaster.png").convert("RGB").resize((R,R),Image.BICUBIC)
def mask5(stem):
    pt=np.asarray(Image.open(SRC/"targets"/f"{stem}_pre_disaster_target.png").convert("L").resize((R,R),Image.NEAREST))
    bld=pt>0; lab=np.zeros((R,R),np.int64); comp,n=ndimage.label(bld)
    rng=np.random.default_rng(abs(hash(stem))%99999)
    for c in range(1,n+1): lab[comp==c]=rng.choice([1,2,3,4],p=[0.1,0.3,0.3,0.3])
    return torch.from_numpy(np.eye(5,dtype=np.float32)[lab].transpose(2,0,1)).unsqueeze(0).to("cuda",dt), bld.any()
def color_transfer(src, ref):  # Reinhard:把 src 的每通道均值/方差对齐到 ref
    s=np.asarray(src).astype(np.float32); r=np.asarray(ref).astype(np.float32)
    out=np.zeros_like(s)
    for c in range(3):
        sm,ss=s[...,c].mean(),s[...,c].std()+1e-6; rm,rs=r[...,c].mean(),r[...,c].std()
        out[...,c]=np.clip((s[...,c]-sm)/ss*rs+rm,0,255)
    return Image.fromarray(out.astype(np.uint8))

cn=NeDS.from_pretrained(str(ROOT/"weights/neds/nds_v1_tier3_512_diffusers_bf16"),torch_dtype=dt)
pipe=DiffusionPipeline.from_pretrained(str(ROOT/"weights/base/stable-diffusion-2-1"),
    custom_pipeline=str(ROOT/"stages/stage_neds/_official/neds_diffusers.py"),
    controlnet=cn,torch_dtype=dt,safety_checker=None,requires_safety_checker=False).to("cuda")
pipe.set_progress_bar_config(disable=True); ev=torch.tensor([2],device="cuda",dtype=torch.int64)
stems=sorted(p.name.replace("_post_disaster_target.png","") for p in (SRC/"targets").glob(f"{EV}_*_post_disaster_target.png"))
random.Random(2026).shuffle(stems); pool=stems[len(stems)//2:]
picks=[]
for s in pool:
    a=np.asarray(Image.open(SRC/"targets"/f"{s}_pre_disaster_target.png").convert("L"))
    if (a>0).sum()>4000: picks.append(s)
    if len(picks)>=N: break
def gen(stem):
    pre=(torch.from_numpy(np.asarray(load(stem,"pre")).astype(np.float32)/255).permute(2,0,1).unsqueeze(0)*2-1).to("cuda",dt)
    m,_=mask5(stem)
    with torch.no_grad():
        return pipe(prompt="A satellite image after a natural disaster.",negative_prompt="",pre_image=pre,post_mask=m,
                    event_label=ev,num_inference_steps=30,guidance_scale=7.5,
                    generator=torch.Generator("cuda").manual_seed(0),height=R,width=R).images[0]
frozen={s:gen(s) for s in picks}
lcfg=LoraConfig(r=2,lora_alpha=2,target_modules=["to_q","to_k","to_v","to_out.0"],init_lora_weights="gaussian")
inject_adapter_in_model(lcfg,pipe.unet); pipe.unet.load_state_dict(torch.load(LORA/"unet_lora.pt"),strict=False)
inject_adapter_in_model(lcfg,pipe.controlnet); pipe.controlnet.load_state_dict(torch.load(LORA/"controlnet_lora.pt"),strict=False)
pipe.unet.eval(); pipe.controlnet.eval()
adapted={s:gen(s) for s in picks}
T=300; canvas=Image.new("RGB",(T*5,T*N),"white")
for i,s in enumerate(picks):
    pre=load(s,"pre")
    cc=color_transfer(adapted[s],pre)
    for j,im in enumerate([pre,load(s,"post"),frozen[s],adapted[s],cc]):
        canvas.paste(im.resize((T,T)),(j*T,i*T))
out=ROOT/"docs/assets/meeting_0630/turkey_adapt_cc.png"; canvas.save(out)
print("saved",out)
