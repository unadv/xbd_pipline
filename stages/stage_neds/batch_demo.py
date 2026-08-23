#!/usr/bin/env python3
"""NeDS 批量生成 demo:pipeline 只加载一次,生成多个场景,拼成 pre|NeDS-post 对比图。"""
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
sys.path.insert(0, str(ROOT / "stages/stage_neds/_official"))
from diffusers import DiffusionPipeline
from neds_diffusers import NeDS

CASES = [  # (stem, event_label)
    ("moore-tornado_00000074", 5),
    ("nepal-flooding_00000014", 0),
    ("hurricane-michael_00000409", 1),
    ("hurricane-florence_00000395", 1),
]
IMGDIR = ROOT / "data_store/stage3/xview2_G3_real_10pct/train/images"
TGTDIR = ROOT / "data_store/stage3/xview2_G3_real_10pct/train/targets"
PAL = np.array([[0,0,0],[255,255,255],[0,200,0],[255,165,0],[255,0,0]], np.uint8)
dtype = torch.bfloat16

controlnet = NeDS.from_pretrained(str(ROOT/"weights/neds/nds_v1_tier3_512_diffusers_bf16"), torch_dtype=dtype)
pipe = DiffusionPipeline.from_pretrained(
    str(ROOT/"weights/base/stable-diffusion-2-1"),
    custom_pipeline=str(ROOT/"stages/stage_neds/_official/neds_diffusers.py"),
    controlnet=controlnet, torch_dtype=dtype,
    safety_checker=None, requires_safety_checker=False,
).to("cuda")
pipe.set_progress_bar_config(disable=True)

def load_pre(stem):
    img = Image.open(IMGDIR/f"{stem}_pre_disaster.png").convert("RGB").resize((512,512), Image.BICUBIC)
    t = torch.from_numpy(np.asarray(img).astype(np.float32)/255.0).permute(2,0,1).unsqueeze(0)
    return t*2-1

def load_mask(stem):
    m = np.asarray(Image.open(TGTDIR/f"{stem}_post_disaster_target.png").convert("L").resize((512,512), Image.NEAREST))
    m = np.clip(m,0,4).astype(np.int64)
    oh = np.eye(5, dtype=np.float32)[m].transpose(2,0,1)
    return torch.from_numpy(oh).unsqueeze(0)

rows = []
for stem, ev in CASES:
    pre = load_pre(stem).to("cuda", dtype)
    mask = load_mask(stem).to("cuda", dtype)
    out = pipe(prompt="A satellite image after a natural disaster.", negative_prompt="",
               pre_image=pre, post_mask=mask, event_label=torch.tensor([ev], device="cuda"),
               num_inference_steps=30, guidance_scale=7.5,
               generator=torch.Generator("cuda").manual_seed(0), height=512, width=512)
    neds = np.asarray(out.images[0].resize((512,512)))
    pre_img = np.asarray(Image.open(IMGDIR/f"{stem}_pre_disaster.png").convert("RGB").resize((512,512)))
    real_post = np.asarray(Image.open(IMGDIR/f"{stem}_post_disaster.png").convert("RGB").resize((512,512)))
    m = np.asarray(Image.open(TGTDIR/f"{stem}_post_disaster_target.png").convert("L").resize((512,512), Image.NEAREST))
    maskc = PAL[np.clip(m,0,4)]
    rows.append(np.concatenate([pre_img, real_post, neds, maskc], axis=1))
    print("done", stem)

montage = np.concatenate(rows, axis=0)
out = ROOT/"data_store/stage3/_copypaste/neds_demo4.png"
Image.fromarray(montage).save(out)
print("saved", out, "| 列: pre | 真实post | NeDS生成post | 损伤mask")
