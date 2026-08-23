#!/usr/bin/env python3
"""为 few-shot 目标事件生成 NeDS 合成(无泄漏):
从目标事件【pool pre 图】(非test)取 pre + 建筑footprint,
按 categorical 采样每栋损毁等级 → mask → NeDS 生成 synth post。
不使用 pool 的损毁标签(只用 pre 的建筑footprint),无泄漏。
用法: python gen_fewshot_synth.py <event> <event_label> <n_out>
"""
import sys, os, random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
sys.path.insert(0, str(ROOT/"stages/stage_neds/_official"))
from diffusers import DiffusionPipeline
from neds_diffusers import NeDS

SRC = ROOT/"data_store/stage3/xview2_E1_real_only/train"   # 全事件源
EVENT = sys.argv[1]
EVLABEL = int(sys.argv[2]) if len(sys.argv) > 2 else 2      # wildfire≈2(猜测)
N_OUT = int(sys.argv[3]) if len(sys.argv) > 3 else 120
# argv[4]=intensity csv "0.1,0.3,0.3,0.3"; argv[5]=输出后缀(默认 synth_neds)
INTENSITY = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0.1, 0.3, 0.3, 0.3]
_OUTNAME = sys.argv[5] if len(sys.argv) > 5 else "synth_neds"
OUT = ROOT/f"data_store/stage3/fewshot/{EVENT}/{_OUTNAME}"
(OUT/"images").mkdir(parents=True, exist_ok=True); (OUT/"targets").mkdir(parents=True, exist_ok=True)
dt = torch.bfloat16

# 复现 prepare_fewshot 的切分,取 pool(非test)
stems = sorted(p.name.replace("_post_disaster_target.png","")
               for p in (SRC/"targets").glob(f"{EVENT}_*_post_disaster_target.png"))
random.Random(2026).shuffle(stems)
pool = stems[int(len(stems)*0.5):]
print(f"{EVENT}: pool={len(pool)} 张可生成", flush=True)

cn = NeDS.from_pretrained(str(ROOT/"weights/neds/nds_v1_tier3_512_diffusers_bf16"), torch_dtype=dt)
pipe = DiffusionPipeline.from_pretrained(
    str(ROOT/"weights/base/stable-diffusion-2-1"),
    custom_pipeline=str(ROOT/"stages/stage_neds/_official/neds_diffusers.py"),
    controlnet=cn, torch_dtype=dt, safety_checker=None, requires_safety_checker=False).to("cuda")
pipe.set_progress_bar_config(disable=True)

def sample_mask(stem, rng):
    """从 pre 建筑footprint 采样每栋损毁等级 → (5通道onehot tensor, 灰度label)"""
    pre_t = np.asarray(Image.open(SRC/"targets"/f"{stem}_pre_disaster_target.png").convert("L").resize((512,512), Image.NEAREST))
    bld = pre_t > 0
    lab = np.zeros((512,512), np.int64)
    comp, n = ndimage.label(bld)
    for c in range(1, n+1):
        lvl = rng.choice([1,2,3,4], p=INTENSITY)   # 每栋抽一个等级
        lab[comp==c] = lvl
    oh = torch.from_numpy(np.eye(5,dtype=np.float32)[lab].transpose(2,0,1)).unsqueeze(0).to("cuda",dt)
    return oh, lab.astype(np.uint8), bld.any()

rng = np.random.default_rng(2026)
made = 0; i = 0
while made < N_OUT:
    stem = pool[i % len(pool)]; i += 1
    mask_t, lab, has_bld = sample_mask(stem, rng)
    if not has_bld:   # 无建筑的瓦片跳过
        continue
    pre = Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").resize((512,512), Image.BICUBIC)
    pre_t = (torch.from_numpy(np.asarray(pre).astype(np.float32)/255).permute(2,0,1).unsqueeze(0)*2-1).to("cuda",dt)
    out = pipe(prompt="A satellite image after a natural disaster.", negative_prompt="",
               pre_image=pre_t, post_mask=mask_t, event_label=torch.tensor([EVLABEL if EVLABEL>=0 else int(np.random.default_rng(1000+made).integers(0,6))],device="cuda"),
               num_inference_steps=30, guidance_scale=7.5,
               generator=torch.Generator("cuda").manual_seed(made), height=512, width=512).images[0]
    name = f"{stem}_neds{made:04d}"
    # pre 用真实 pre(放大回1024),post 用生成,pre_target=binary, post_target=采样label
    Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").save(OUT/"images"/f"{name}_pre_disaster.png")
    out.resize((1024,1024)).save(OUT/"images"/f"{name}_post_disaster.png")
    Image.open(SRC/"targets"/f"{stem}_pre_disaster_target.png").save(OUT/"targets"/f"{name}_pre_disaster_target.png")
    Image.fromarray(np.array(Image.fromarray(lab).resize((1024,1024), Image.NEAREST))).save(OUT/"targets"/f"{name}_post_disaster_target.png")
    made += 1
    if made % 30 == 0: print(f"  {made}/{N_OUT}", flush=True)
print(f"done. synth={made} -> {OUT}", flush=True)
