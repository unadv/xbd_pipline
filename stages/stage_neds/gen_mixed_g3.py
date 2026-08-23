#!/usr/bin/env python3
"""用 NeDS 对 G3 的 917 张真实图重渲染 post(条件=真实pre + 真实损伤mask),
产出 917 合成对(真实pre, NeDS-post, 真实label),组装成 G3neds split(917真实+917合成)。
pipeline 只加载一次。event_label 按事件关键词猜测(近似,见 EVENT_MAP)。"""
import os, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
sys.path.insert(0, str(ROOT / "stages/stage_neds/_official"))
from diffusers import DiffusionPipeline
from neds_diffusers import NeDS

# 可指定:  python gen_mixed_g3.py <base_split_name> <out_split_name>
_BASE = sys.argv[1] if len(sys.argv) > 1 else "xview2_G3_real_10pct"
_OUT  = sys.argv[2] if len(sys.argv) > 2 else "xview2_G3neds"
G3 = ROOT/f"data_store/stage3/{_BASE}/train"
OUT = ROOT/f"data_store/stage3/{_OUT}"
(OUT/"train/images").mkdir(parents=True, exist_ok=True)
(OUT/"train/targets").mkdir(parents=True, exist_ok=True)
dtype = torch.bfloat16

# 事件关键词 -> event_label(近似猜测,Embedding(7))
EVENT_MAP = {"flood":0,"hurricane":1,"wildfire":2,"fire":2,"bushfire":2,
             "tornado":3,"volcano":4,"earthquake":5,"tsunami":6}
def ev_of(stem):
    s = stem.lower()
    for k,v in EVENT_MAP.items():
        if k in s: return v
    return 0

def link(src,dst):
    if not Path(dst).exists(): os.symlink(os.path.abspath(src), dst)

cn = NeDS.from_pretrained(str(ROOT/"weights/neds/nds_v1_tier3_512_diffusers_bf16"), torch_dtype=dtype)
pipe = DiffusionPipeline.from_pretrained(
    str(ROOT/"weights/base/stable-diffusion-2-1"),
    custom_pipeline=str(ROOT/"stages/stage_neds/_official/neds_diffusers.py"),
    controlnet=cn, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False,
).to("cuda")
pipe.set_progress_bar_config(disable=True)

stems = sorted(p.name.replace("_post_disaster_target.png","") for p in (G3/"targets").glob("*_post_disaster_target.png"))
print(f"G3 reals: {len(stems)}")

# 先把 917 真实软链入 OUT
for s in stems:
    for suf in ["_pre_disaster.png","_post_disaster.png"]:
        link(G3/"images"/f"{s}{suf}", OUT/"train/images"/f"{s}{suf}")
    for suf in ["_pre_disaster_target.png","_post_disaster_target.png"]:
        link(G3/"targets"/f"{s}{suf}", OUT/"train/targets"/f"{s}{suf}")

def load_pre(s):
    img = Image.open(G3/"images"/f"{s}_pre_disaster.png").convert("RGB").resize((512,512), Image.BICUBIC)
    return (torch.from_numpy(np.asarray(img).astype(np.float32)/255).permute(2,0,1).unsqueeze(0)*2-1).to("cuda",dtype)
def load_mask(s):
    m = np.asarray(Image.open(G3/"targets"/f"{s}_post_disaster_target.png").convert("L").resize((512,512),Image.NEAREST))
    m = np.clip(m,0,4).astype(np.int64)
    return torch.from_numpy(np.eye(5,dtype=np.float32)[m].transpose(2,0,1)).unsqueeze(0).to("cuda",dtype)

for i,s in enumerate(stems):
    out = pipe(prompt="A satellite image after a natural disaster.", negative_prompt="",
               pre_image=load_pre(s), post_mask=load_mask(s),
               event_label=torch.tensor([ev_of(s)],device="cuda"),
               num_inference_steps=30, guidance_scale=7.5,
               generator=torch.Generator("cuda").manual_seed(0), height=512, width=512)
    post = out.images[0].resize((1024,1024))
    name = f"{s}_nedssynth"
    # pre = 复制真实 pre;post = NeDS 生成;targets = 真实(label 对齐)
    link(G3/"images"/f"{s}_pre_disaster.png", OUT/"train/images"/f"{name}_pre_disaster.png")
    post.save(OUT/"train/images"/f"{name}_post_disaster.png")
    link(G3/"targets"/f"{s}_pre_disaster_target.png", OUT/"train/targets"/f"{name}_pre_disaster_target.png")
    link(G3/"targets"/f"{s}_post_disaster_target.png", OUT/"train/targets"/f"{name}_post_disaster_target.png")
    if (i+1)%100==0: print(f"  {i+1}/{len(stems)}")

# hold/test 链真实(用 base split 的)
for sub in ["hold","test"]:
    link(ROOT/f"data_store/stage3/{_BASE}/{sub}", OUT/sub)
print("done. train pairs:", len(list((OUT/'train/targets').glob('*_post_disaster_target.png'))))
