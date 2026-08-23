#!/usr/bin/env python3
"""FLUX.2 klein 全力一击:长指令式 prompt + 真实损毁 image_reference + 等级区分测试。"""
from pathlib import Path
import numpy as np, torch, traceback
from PIL import Image
from scipy import ndimage
from diffusers import Flux2KleinInpaintPipeline

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
SRC = ROOT/"data_store/stage3/xview2_E1_real_only/train"
OUT = ROOT/"outputs/flux2_strong"; OUT.mkdir(parents=True, exist_ok=True)
RES = 1024

def load(stem, kind):  # kind: pre / post
    return Image.open(SRC/"images"/f"{stem}_{kind}_disaster.png").convert("RGB").resize((RES,RES), Image.BICUBIC)
def mask_of(stem):
    pt = np.asarray(Image.open(SRC/"targets"/f"{stem}_pre_disaster_target.png").convert("L").resize((RES,RES), Image.NEAREST))
    return Image.fromarray((ndimage.binary_dilation(pt>0, iterations=4)*255).astype(np.uint8))

# 长指令式 prompt(自然语言,FLUX.2 的 VLM 文编更吃这个)
WILDFIRE = {
 "minor":     "This is an overhead aerial satellite image of a suburban neighborhood after a wildfire. The houses are still standing but show minor fire damage: roofs are scorched and stained dark with soot, burn marks surround the buildings, and nearby vegetation is singed brown. The building structures and roof outlines remain clearly intact.",
 "major":     "This is an overhead aerial satellite image of a suburban neighborhood after a wildfire. The houses have major fire damage: roofs are partially burned through and collapsed, walls are charred and broken, heavy black soot covers the structures, yet the rectangular building footprints are still recognizable.",
 "destroyed": "This is an overhead aerial satellite image of a suburban neighborhood completely destroyed by a wildfire. Where intact houses once stood there are now only burned-out building footprints: charred black foundation slabs, grey ash, soot and rubble. The roofs and walls are entirely gone. Make it look exactly like a real post-wildfire satellite damage image, matching the burned appearance of the reference image.",
}
HURRICANE = {
 "destroyed": "This is an overhead aerial satellite image of a neighborhood destroyed by a hurricane. The buildings are flattened: roofs torn off and collapsed, walls broken, scattered piles of brown debris and splintered wood where houses stood, surrounding area littered with wreckage. Make it look exactly like a real post-hurricane satellite damage image, matching the destruction in the reference image.",
}

JOBS = [
 # (target_stem, ref_stem, prompt_dict, levels, seeds)
 ("santa-rosa-wildfire_00000180", "santa-rosa-wildfire_00000063", WILDFIRE, ["destroyed","major","minor"], [1,2]),
 ("hurricane-michael_00000220",   "hurricane-michael_00000404",   HURRICANE, ["destroyed"], [1,2]),
]

pipe = Flux2KleinInpaintPipeline.from_pretrained(str(ROOT/"weights/base/flux2-klein-4b"), torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload(); pipe.set_progress_bar_config(disable=True)

for tgt, ref, pdict, levels, seeds in JOBS:
    pre = load(tgt,"pre"); mask = mask_of(tgt); refimg = load(ref,"post")
    for lvl in levels:
        prompt = pdict[lvl]
        these_seeds = seeds if lvl==levels[0] else [seeds[0]]   # 只对主等级多 seed
        for sd in these_seeds:
            tag = f"{tgt}__{lvl}__ref__s{sd}"
            print(f"生成 {tag} ...", flush=True)
            try:
                post = pipe(prompt=prompt, image=pre, mask_image=mask, image_reference=refimg,
                            height=RES, width=RES, strength=1.0, num_inference_steps=32,
                            generator=torch.Generator("cuda").manual_seed(sd)).images[0]
            except Exception as e:
                print("  image_reference 失败,退回无参考:", repr(e))
                post = pipe(prompt=prompt, image=pre, mask_image=mask,
                            height=RES, width=RES, strength=1.0, num_inference_steps=32,
                            generator=torch.Generator("cuda").manual_seed(sd)).images[0]
            canvas = Image.new("RGB",(RES*4,RES),"white")
            canvas.paste(pre,(0,0)); canvas.paste(mask.convert("RGB"),(RES,0))
            canvas.paste(refimg,(RES*2,0)); canvas.paste(post,(RES*3,0))
            canvas.save(OUT/f"{tag}_cmp.png")     # pre|mask|ref|post
            post.save(OUT/f"{tag}_post.png")
print("done ->", OUT, flush=True)
