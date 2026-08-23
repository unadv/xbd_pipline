#!/usr/bin/env python3
"""event_label 0..6 扫一遍:同一 pre+mask+seed,看每个编号生成什么(烟雾/干净损毁/...)。
用法: python sweep_event_label.py <event> <stem(可选)>
"""
import sys, glob, random
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
sys.path.insert(0, str(ROOT/"stages/stage_neds/_official"))
from diffusers import DiffusionPipeline
from neds_diffusers import NeDS

SRC = ROOT/"data_store/stage3/xview2_E1_real_only/train"
EVENT = sys.argv[1] if len(sys.argv)>1 else "santa-rosa-wildfire"
dt = torch.bfloat16
def fnt(s):
    try: return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",s,index=2)
    except: return ImageFont.load_default()

# 选一张有建筑的瓦片
stems=sorted(p.name.replace("_pre_disaster.png","") for p in (SRC/"images").glob(f"{EVENT}_*_pre_disaster.png"))
random.Random(3).shuffle(stems)
stem=sys.argv[2] if len(sys.argv)>2 else None
if not stem:
    for s in stems:
        t=np.asarray(Image.open(SRC/"targets"/f"{s}_pre_disaster_target.png").convert("L"))
        if (t>0).sum()>30000: stem=s; break
print("用瓦片:", stem, flush=True)

cn=NeDS.from_pretrained(str(ROOT/"weights/neds/nds_v1_tier3_512_diffusers_bf16"), torch_dtype=dt)
pipe=DiffusionPipeline.from_pretrained(str(ROOT/"weights/base/stable-diffusion-2-1"),
    custom_pipeline=str(ROOT/"stages/stage_neds/_official/neds_diffusers.py"),
    controlnet=cn, torch_dtype=dt, safety_checker=None, requires_safety_checker=False).to("cuda")
pipe.set_progress_bar_config(disable=True)

pre512=Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").resize((512,512),Image.BICUBIC)
pre_t=(torch.from_numpy(np.asarray(pre512).astype(np.float32)/255).permute(2,0,1).unsqueeze(0)*2-1).to("cuda",dt)
# 采样损毁 mask(全栋 major/destroyed,信号明显)
pt=np.asarray(Image.open(SRC/"targets"/f"{stem}_pre_disaster_target.png").convert("L").resize((512,512),Image.NEAREST))
bld=pt>0; lab=np.zeros((512,512),np.int64); comp,n=ndimage.label(bld)
rng=np.random.default_rng(0)
for c in range(1,n+1): lab[comp==c]=rng.choice([2,3,4])
mask_t=torch.from_numpy(np.eye(5,dtype=np.float32)[lab].transpose(2,0,1)).unsqueeze(0).to("cuda",dt)

T=320; imgs=[("真实pre",pre512.resize((T,T)))]
for ev in range(7):
    out=pipe(prompt="A satellite image after a natural disaster.", negative_prompt="",
             pre_image=pre_t, post_mask=mask_t, event_label=torch.tensor([ev],device="cuda"),
             num_inference_steps=30, guidance_scale=7.5,
             generator=torch.Generator("cuda").manual_seed(0), height=512, width=512).images[0]
    imgs.append((f"label={ev}", out.resize((T,T))))
    print("done", ev, flush=True)

cols=len(imgs); canvas=Image.new("RGB",(cols*T, T+26),"white"); d=ImageDraw.Draw(canvas); f=fnt(15)
for i,(name,im) in enumerate(imgs):
    canvas.paste(im,(i*T,26)); d.text((i*T+4,4),name,fill="black",font=f)
out=ROOT/f"outputs/event_label_sweep_{EVENT}.png"; canvas.save(out)
print("saved", out, flush=True)
