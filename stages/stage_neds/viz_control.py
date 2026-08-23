#!/usr/bin/env python3
"""NeDS 可控性可视化:同一场景 扫 灾害类型 / 损毁等级。"""
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
sys.path.insert(0, str(ROOT / "stages/stage_neds/_official"))
from diffusers import DiffusionPipeline
from neds_diffusers import NeDS

STEM = "moore-tornado_00000074"
IMG = ROOT/"data_store/stage3/xview2_G3_real_10pct/train/images"
TGT = ROOT/"data_store/stage3/xview2_G3_real_10pct/train/targets"
dtype = torch.bfloat16

cn = NeDS.from_pretrained(str(ROOT/"weights/neds/nds_v1_tier3_512_diffusers_bf16"), torch_dtype=dtype)
pipe = DiffusionPipeline.from_pretrained(
    str(ROOT/"weights/base/stable-diffusion-2-1"),
    custom_pipeline=str(ROOT/"stages/stage_neds/_official/neds_diffusers.py"),
    controlnet=cn, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False,
).to("cuda")
pipe.set_progress_bar_config(disable=True)

pre_img = Image.open(IMG/f"{STEM}_pre_disaster.png").convert("RGB").resize((512,512), Image.BICUBIC)
pre_t = (torch.from_numpy(np.asarray(pre_img).astype(np.float32)/255).permute(2,0,1).unsqueeze(0)*2-1).to("cuda", dtype)
# 建筑位置(用 pre_target 二值楼掩膜)
bld = np.asarray(Image.open(TGT/f"{STEM}_pre_disaster_target.png").convert("L").resize((512,512), Image.NEAREST)) > 0
real_post_mask = np.asarray(Image.open(TGT/f"{STEM}_post_disaster_target.png").convert("L").resize((512,512), Image.NEAREST))

def onehot(lab):
    lab = np.clip(lab,0,4).astype(np.int64)
    return torch.from_numpy(np.eye(5,dtype=np.float32)[lab].transpose(2,0,1)).unsqueeze(0).to("cuda", dtype)

def gen(mask_t, ev):
    out = pipe(prompt="A satellite image after a natural disaster.", negative_prompt="",
               pre_image=pre_t, post_mask=mask_t, event_label=torch.tensor([ev], device="cuda"),
               num_inference_steps=30, guidance_scale=7.5,
               generator=torch.Generator("cuda").manual_seed(0), height=512, width=512)
    return np.asarray(out.images[0].resize((512,512)))

def label(arr, txt):
    im = Image.fromarray(arr.copy()); d=ImageDraw.Draw(im)
    d.rectangle([0,0,512,22], fill=(0,0,0)); d.text((5,4), txt, fill=(255,255,0))
    return np.asarray(im)

pre_np = label(np.asarray(pre_img), "PRE (input)")

# 组1:灾害类型扫(用真实 mask)
rm = onehot(real_post_mask)
row1 = [pre_np] + [label(gen(rm, ev), f"event={ev}") for ev in range(6)]
# 组2:损毁等级扫(建筑全设同一级)
lv_name = {1:"all NO-damage",2:"all MINOR",3:"all MAJOR",4:"all DESTROYED"}
row2 = [pre_np] + [label(gen(onehot(np.where(bld,lv,0)), 5), lv_name[lv]) for lv in (1,2,3,4)]

def strip(rows):
    w = max(len(r) for r in rows)
    rows = [r+[np.zeros_like(r[0])]*(w-len(r)) for r in rows]
    return np.concatenate([np.concatenate(r,axis=1) for r in rows], axis=0)

Image.fromarray(strip([row1])).save(ROOT/"data_store/stage3/_copypaste/neds_event_sweep.png")
Image.fromarray(strip([row2])).save(ROOT/"data_store/stage3/_copypaste/neds_damage_sweep.png")
print("saved neds_event_sweep.png (灾害类型 0-5) 和 neds_damage_sweep.png (损毁等级)")
