#!/usr/bin/env python3
"""用适配后的 NeDS(注入已训 LoRA)生成合成,输出 synth_neds_adapted。
用法: python gen_neds_adapted.py <event> <lora_dir> <event_label> <n_out>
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
from peft import LoraConfig, inject_adapter_in_model

SRC = ROOT/"data_store/stage3/xview2_E1_real_only/train"
EVENT = sys.argv[1]
LORA_DIR = Path(sys.argv[2])
EVLABEL = int(sys.argv[3]) if len(sys.argv)>3 else 2
N_OUT = int(sys.argv[4]) if len(sys.argv)>4 else 120
RANK = int(sys.argv[5]) if len(sys.argv)>5 else 8
INTENSITY=[0.1,0.3,0.3,0.3]
dt = torch.bfloat16
OUTNAME = sys.argv[6] if len(sys.argv)>6 else "synth_neds_adapted"
OUT = ROOT/f"data_store/stage3/fewshot/{EVENT}/{OUTNAME}"
(OUT/"images").mkdir(parents=True,exist_ok=True); (OUT/"targets").mkdir(parents=True,exist_ok=True)

stems=sorted(p.name.replace("_post_disaster_target.png","") for p in (SRC/"targets").glob(f"{EVENT}_*_post_disaster_target.png"))
random.Random(2026).shuffle(stems); pool=stems[len(stems)//2:]
print(f"{EVENT}: pool={len(pool)}", flush=True)

cn=NeDS.from_pretrained(str(ROOT/"weights/neds/nds_v1_tier3_512_diffusers_bf16"), torch_dtype=dt)
pipe=DiffusionPipeline.from_pretrained(str(ROOT/"weights/base/stable-diffusion-2-1"),
    custom_pipeline=str(ROOT/"stages/stage_neds/_official/neds_diffusers.py"),
    controlnet=cn, torch_dtype=dt, safety_checker=None, requires_safety_checker=False).to("cuda")
pipe.set_progress_bar_config(disable=True)
# 注入并加载 LoRA
lcfg=LoraConfig(r=RANK,lora_alpha=RANK,target_modules=["to_q","to_k","to_v","to_out.0"],init_lora_weights="gaussian")
if (LORA_DIR/"unet_lora.pt").exists():
    inject_adapter_in_model(lcfg, pipe.unet); pipe.unet.load_state_dict(torch.load(LORA_DIR/"unet_lora.pt"),strict=False)
if (LORA_DIR/"controlnet_lora.pt").exists():
    inject_adapter_in_model(lcfg, pipe.controlnet); pipe.controlnet.load_state_dict(torch.load(LORA_DIR/"controlnet_lora.pt"),strict=False)
pipe.unet.eval(); pipe.controlnet.eval()
print(f"已加载适配 LoRA: {LORA_DIR}", flush=True)

def sample_mask(stem,rng):
    pt=np.asarray(Image.open(SRC/"targets"/f"{stem}_pre_disaster_target.png").convert("L").resize((512,512),Image.NEAREST))
    bld=pt>0; lab=np.zeros((512,512),np.int64); comp,n=ndimage.label(bld)
    for c in range(1,n+1): lab[comp==c]=rng.choice([1,2,3,4],p=INTENSITY)
    oh=torch.from_numpy(np.eye(5,dtype=np.float32)[lab].transpose(2,0,1)).unsqueeze(0).to("cuda",dt)
    return oh, lab.astype(np.uint8), bld.any()

rng=np.random.default_rng(2026); made=0; i=0
while made<N_OUT:
    stem=pool[i%len(pool)]; i+=1
    mask_t,lab,has=sample_mask(stem,rng)
    if not has: continue
    pre=Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").resize((512,512),Image.BICUBIC)
    pre_t=(torch.from_numpy(np.asarray(pre).astype(np.float32)/255).permute(2,0,1).unsqueeze(0)*2-1).to("cuda",dt)
    out=pipe(prompt="A satellite image after a natural disaster.", negative_prompt="",
             pre_image=pre_t, post_mask=mask_t, event_label=torch.tensor([EVLABEL if EVLABEL>=0 else int(np.random.default_rng(1000+made).integers(0,6))],device="cuda"),
             num_inference_steps=30, guidance_scale=7.5,
             generator=torch.Generator("cuda").manual_seed(made), height=512, width=512).images[0]
    name=f"{stem}_neds{made:04d}"
    Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").save(OUT/"images"/f"{name}_pre_disaster.png")
    out.resize((1024,1024)).save(OUT/"images"/f"{name}_post_disaster.png")
    Image.open(SRC/"targets"/f"{stem}_pre_disaster_target.png").save(OUT/"targets"/f"{name}_pre_disaster_target.png")
    Image.fromarray(np.array(Image.fromarray(lab).resize((1024,1024),Image.NEAREST))).save(OUT/"targets"/f"{name}_post_disaster_target.png")
    made+=1
    if made%30==0: print(f"  {made}/{N_OUT}",flush=True)
print(f"done -> {OUT}",flush=True)
