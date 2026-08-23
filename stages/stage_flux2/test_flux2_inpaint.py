#!/usr/bin/env python3
"""FLUX.2-klein masked-inpaint 关卡B测试:真实 pre 图 + 建筑footprint mask → 损毁后图。
输出 pre|mask|post 横向拼图,人工看真实度。不涉及训练/标签流程。
"""
import sys, glob, random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
SRC = ROOT/"data_store/stage3/xview2_E1_real_only/train"
OUT = ROOT/"outputs/flux2_test"; OUT.mkdir(parents=True, exist_ok=True)
RES = 1024

# 每个目标事件:取几张 pre + 对应灾种 prompt
JOBS = [
    ("santa-rosa-wildfire", 2,
     "a high-resolution overhead satellite image of a residential neighborhood after a wildfire, "
     "buildings burned down to charred foundations, ash and scorched rubble, blackened ground"),
    ("hurricane-michael", 2,
     "a high-resolution overhead satellite image after a major hurricane, buildings with collapsed "
     "and torn-off roofs, scattered debris, destroyed structures, damaged streets"),
]

from diffusers import Flux2KleinInpaintPipeline
pipe = Flux2KleinInpaintPipeline.from_pretrained(
    str(ROOT/"weights/base/flux2-klein-4b"), torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()          # 4B+8B文编,24G卡用offload稳
pipe.set_progress_bar_config(disable=True)

def building_mask(stem):
    pt = np.asarray(Image.open(SRC/"targets"/f"{stem}_pre_disaster_target.png").convert("L").resize((RES,RES), Image.NEAREST))
    bld = (pt > 0)
    bld = ndimage.binary_dilation(bld, iterations=4)   # 稍扩,容纳废墟外溢
    return Image.fromarray((bld*255).astype(np.uint8)), bld.sum()

made = 0
for ev, n, prompt in JOBS:
    stems = sorted(p.name.replace("_pre_disaster.png","")
                   for p in (SRC/"images").glob(f"{ev}_*_pre_disaster.png"))
    random.Random(7).shuffle(stems)
    picked = 0
    for stem in stems:
        if picked >= n: break
        mask, area = building_mask(stem)
        if area < 2000:    # 跳过几乎没建筑的瓦片
            continue
        pre = Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").resize((RES,RES), Image.BICUBIC)
        print(f"[{ev}] {stem} 生成中...", flush=True)
        post = pipe(prompt=prompt, image=pre, mask_image=mask,
                    height=RES, width=RES, num_inference_steps=28, guidance_scale=4.0,
                    generator=torch.Generator("cuda").manual_seed(0)).images[0]
        # 横向拼图 pre | mask | post
        canvas = Image.new("RGB", (RES*3, RES), "white")
        canvas.paste(pre, (0,0)); canvas.paste(mask.convert("RGB"), (RES,0)); canvas.paste(post, (RES*2,0))
        canvas.resize((RES*3//2, RES//2)).save(OUT/f"{ev}_{stem}_cmp.png")
        post.save(OUT/f"{ev}_{stem}_post.png")
        picked += 1; made += 1
print(f"done. {made} 张 -> {OUT}", flush=True)
