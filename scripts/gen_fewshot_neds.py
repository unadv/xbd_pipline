#!/usr/bin/env python3
"""NeDS few-shot 合成(匹配 FLUX 的同源瓦片+同采样掩码, 只换生成器 → apples-to-apples)。
复用 gen_fewshot_flux.py 的 pool迭代+mask采样(同 rng2026), 生成器换成 NeDS(SD2.1+ControlNet, one-hot mask+event_label)。
用法: gen_fewshot_neds.py <N_total>"""
import sys, os, random, glob
from pathlib import Path
import numpy as np, torch
from PIL import Image
from scipy import ndimage
ROOT=Path("/media/csudxy504/zl/xbd_pipeline_v4")
sys.path.insert(0, str(ROOT/"stages/stage_neds/_official"))
from diffusers import DiffusionPipeline
from neds_diffusers import NeDS
SRC=ROOT/"data_store/stage3/xview2_E1_real_only/train"
OUT=ROOT/"data_store/stage3/fewshot_flux_g1/synth_neds"   # 同few-shot目录旁, 便于组装neds版
(OUT/"images").mkdir(parents=True,exist_ok=True); (OUT/"targets").mkdir(parents=True,exist_ok=True)
N_TOTAL=int(sys.argv[1]) if len(sys.argv)>1 else 89
INTENSITY=[0.1,0.3,0.3,0.3]; dt=torch.bfloat16
# 灾种→NeDS event_label(7类, 关键词映射)
def evlabel(ev):
    e=ev.lower()
    for kw,i in [("fire",0),("bushfire",0),("wildfire",0),("flood",1),("hurricane",2),("tornado",3),("tsunami",4),("volcano",5),("earthquake",6)]:
        if kw in e: return i
    return 0
EVENTS=sorted(set(Path(p).name.split('_0')[0] for p in glob.glob(f"{ROOT}/data_store/stage3/xview2_G1_real_1pct/train/images/*_post_disaster.png")))
print(f"事件({len(EVENTS)})",flush=True)
cn=NeDS.from_pretrained(str(ROOT/"weights/neds/nds_v1_tier3_512_diffusers_bf16"),torch_dtype=dt)
pipe=DiffusionPipeline.from_pretrained(str(ROOT/"weights/base/stable-diffusion-2-1"),
    custom_pipeline=str(ROOT/"stages/stage_neds/_official/neds_diffusers.py"),
    controlnet=cn,torch_dtype=dt,safety_checker=None,requires_safety_checker=False).to("cuda")
pipe.set_progress_bar_config(disable=True)
def pool_of(ev):
    stems=sorted(p.name.replace("_post_disaster_target.png","") for p in (SRC/"targets").glob(f"{ev}_*_post_disaster_target.png"))
    random.Random(2026).shuffle(stems); return stems[len(stems)//2:]
pools={ev:pool_of(ev) for ev in EVENTS}; pools={k:v for k,v in pools.items() if v}
rng=np.random.default_rng(2026); made=0; evs=list(pools.keys()); ei=0; idx={e:0 for e in evs}
while made<N_TOTAL and evs:
    ev=evs[ei%len(evs)]; ei+=1; pl=pools[ev]; stem=pl[idx[ev]%len(pl)]; idx[ev]+=1
    pt=SRC/"targets"/f"{stem}_pre_disaster_target.png"
    if not pt.exists(): continue
    pre_t=np.asarray(Image.open(pt).convert("L").resize((512,512),Image.NEAREST)); bld=pre_t>0
    if not bld.any(): continue
    comp,n=ndimage.label(bld); lab=np.zeros((512,512),np.int64)
    for c in range(1,n+1): lab[comp==c]=rng.choice([1,2,3,4],p=INTENSITY)
    oh=torch.from_numpy(np.eye(5,dtype=np.float32)[lab].transpose(2,0,1)).unsqueeze(0).to("cuda",dt)
    pre=Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").resize((512,512),Image.BICUBIC)
    pre_tt=(torch.from_numpy(np.asarray(pre).astype(np.float32)/255).permute(2,0,1).unsqueeze(0)*2-1).to("cuda",dt)
    out=pipe(prompt="A satellite image after a natural disaster.",negative_prompt="",pre_image=pre_tt,post_mask=oh,
        event_label=torch.tensor([evlabel(ev)],device="cuda"),num_inference_steps=30,guidance_scale=7.5,
        generator=torch.Generator("cuda").manual_seed(made),height=512,width=512).images[0]
    name=f"{stem}_neds{made:04d}"
    Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").save(OUT/"images"/f"{name}_pre_disaster.png")
    out.resize((1024,1024)).save(OUT/"images"/f"{name}_post_disaster.png")
    Image.open(pt).save(OUT/"targets"/f"{name}_pre_disaster_target.png")
    Image.fromarray(np.array(Image.fromarray(lab.astype(np.uint8)).resize((1024,1024),Image.NEAREST))).save(OUT/"targets"/f"{name}_post_disaster_target.png")
    made+=1
    if made%30==0: print(f"  {made}/{N_TOTAL}",flush=True)
print(f"FEWSHOT-NEDS-DONE synth={made} -> {OUT}",flush=True)
