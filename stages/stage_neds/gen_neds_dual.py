#!/usr/bin/env python3
"""同一次 NeDS 生成,输出两版:整图重生成(synth_neds) + 背景保留合成(synth_neds_bgkeep)。
背景保留 = 生成post·羽化建筑mask + 真实pre·(1-mask),同分辨率(512)融合后再放大,避免接缝/锐度不匹配。
用法: python gen_neds_dual.py <event> <event_label> <n_out>
"""
import sys, random
from pathlib import Path
import numpy as np, torch
from PIL import Image
from scipy import ndimage

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
sys.path.insert(0, str(ROOT/"stages/stage_neds/_official"))
from diffusers import DiffusionPipeline
from neds_diffusers import NeDS

SRC = ROOT/"data_store/stage3/xview2_E1_real_only/train"
EVENT = sys.argv[1] if len(sys.argv)>1 else "mexico-earthquake"
EVLABEL = int(sys.argv[2]) if len(sys.argv)>2 else 2          # 地震未见,猜测值
N_OUT = int(sys.argv[3]) if len(sys.argv)>3 else 120
INTENSITY = [0.1,0.3,0.3,0.3]
dt = torch.bfloat16
OUT_W = ROOT/f"data_store/stage3/fewshot/{EVENT}/synth_neds"
OUT_B = ROOT/f"data_store/stage3/fewshot/{EVENT}/synth_neds_bgkeep"
for o in (OUT_W,OUT_B):
    (o/"images").mkdir(parents=True,exist_ok=True); (o/"targets").mkdir(parents=True,exist_ok=True)

stems = sorted(p.name.replace("_post_disaster_target.png","")
               for p in (SRC/"targets").glob(f"{EVENT}_*_post_disaster_target.png"))
random.Random(2026).shuffle(stems)
pool = stems[len(stems)//2:]
print(f"{EVENT}: pool={len(pool)}", flush=True)

cn = NeDS.from_pretrained(str(ROOT/"weights/neds/nds_v1_tier3_512_diffusers_bf16"), torch_dtype=dt)
pipe = DiffusionPipeline.from_pretrained(str(ROOT/"weights/base/stable-diffusion-2-1"),
    custom_pipeline=str(ROOT/"stages/stage_neds/_official/neds_diffusers.py"),
    controlnet=cn, torch_dtype=dt, safety_checker=None, requires_safety_checker=False).to("cuda")
pipe.set_progress_bar_config(disable=True)

def sample_mask(stem, rng):
    pre_t = np.asarray(Image.open(SRC/"targets"/f"{stem}_pre_disaster_target.png").convert("L").resize((512,512),Image.NEAREST))
    bld = pre_t>0; lab=np.zeros((512,512),np.int64)
    comp,n = ndimage.label(bld)
    for c in range(1,n+1):
        lab[comp==c] = rng.choice([1,2,3,4],p=INTENSITY)
    oh = torch.from_numpy(np.eye(5,dtype=np.float32)[lab].transpose(2,0,1)).unsqueeze(0).to("cuda",dt)
    return oh, lab.astype(np.uint8), bld

rng = np.random.default_rng(2026); made=0; i=0
while made < N_OUT:
    stem = pool[i % len(pool)]; i+=1
    mask_t, lab, bld = sample_mask(stem, rng)
    if not bld.any(): continue
    pre512 = Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").resize((512,512),Image.BICUBIC)
    pre_t = (torch.from_numpy(np.asarray(pre512).astype(np.float32)/255).permute(2,0,1).unsqueeze(0)*2-1).to("cuda",dt)
    out = pipe(prompt="A satellite image after a natural disaster.", negative_prompt="",
               pre_image=pre_t, post_mask=mask_t, event_label=torch.tensor([EVLABEL],device="cuda"),
               num_inference_steps=30, guidance_scale=7.5,
               generator=torch.Generator("cuda").manual_seed(made), height=512, width=512).images[0]
    gen512 = np.asarray(out).astype(np.float32)
    pre_np = np.asarray(pre512).astype(np.float32)
    # 羽化建筑 alpha(512)
    bd = ndimage.binary_dilation(bld, iterations=6).astype(np.float32)
    alpha = np.clip(ndimage.gaussian_filter(bd, sigma=3),0,1)[...,None]
    comp = (gen512*alpha + pre_np*(1-alpha)).astype(np.uint8)

    name = f"{stem}_neds{made:04d}"
    real_pre_1024 = Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB")
    pre_tgt = Image.open(SRC/"targets"/f"{stem}_pre_disaster_target.png")
    post_tgt = Image.fromarray(np.array(Image.fromarray(lab).resize((1024,1024),Image.NEAREST)))
    for o, post_img in [(OUT_W, out.resize((1024,1024))),
                        (OUT_B, Image.fromarray(comp).resize((1024,1024),Image.BICUBIC))]:
        real_pre_1024.save(o/"images"/f"{name}_pre_disaster.png")
        post_img.save(o/"images"/f"{name}_post_disaster.png")
        pre_tgt.save(o/"targets"/f"{name}_pre_disaster_target.png")
        post_tgt.save(o/"targets"/f"{name}_post_disaster_target.png")
    made+=1
    if made%30==0: print(f"  {made}/{N_OUT}",flush=True)
print(f"done. whole->{OUT_W}  bgkeep->{OUT_B}",flush=True)
