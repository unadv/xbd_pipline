#!/usr/bin/env python3
"""strength=1.0 + 直白损毁 prompt 复测,给 FLUX.2 klein 最好机会。"""
from pathlib import Path
import numpy as np, torch
from PIL import Image
from scipy import ndimage
from diffusers import Flux2KleinInpaintPipeline

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
SRC = ROOT/"data_store/stage3/xview2_E1_real_only/train"
OUT = ROOT/"outputs/flux2_test"; OUT.mkdir(parents=True, exist_ok=True)
RES = 1024
CASES = [
    ("santa-rosa-wildfire_00000180",
     "aerial satellite top-down view, houses completely burned down by wildfire, only charred "
     "rectangular foundations and grey ash remain, no roofs, total destruction"),
    ("hurricane-michael_00000220",
     "aerial satellite top-down view, buildings flattened and destroyed by hurricane, piles of "
     "brown debris and broken wood where houses stood, collapsed roofs, total devastation"),
]
pipe = Flux2KleinInpaintPipeline.from_pretrained(str(ROOT/"weights/base/flux2-klein-4b"), torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload(); pipe.set_progress_bar_config(disable=True)

for stem, prompt in CASES:
    pt = np.asarray(Image.open(SRC/"targets"/f"{stem}_pre_disaster_target.png").convert("L").resize((RES,RES), Image.NEAREST))
    mask = Image.fromarray((ndimage.binary_dilation(pt>0, iterations=4)*255).astype(np.uint8))
    pre = Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").resize((RES,RES), Image.BICUBIC)
    print(f"{stem} strength=1.0 生成中...", flush=True)
    post = pipe(prompt=prompt, image=pre, mask_image=mask, height=RES, width=RES,
                strength=1.0, num_inference_steps=32,
                generator=torch.Generator("cuda").manual_seed(1)).images[0]
    canvas = Image.new("RGB", (RES*3, RES), "white")
    canvas.paste(pre,(0,0)); canvas.paste(mask.convert("RGB"),(RES,0)); canvas.paste(post,(RES*2,0))
    canvas.save(OUT/f"{stem}_s1_cmp.png")
    post.save(OUT/f"{stem}_s1_post.png")
print("done", flush=True)
