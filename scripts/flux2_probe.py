#!/usr/bin/env python3
"""可控性探针:同一灾前图 + 同一建筑轮廓,mask等级 1→2→3→4 递增,epoch1 LoRA 各生成,
看损毁是否随等级加重。一次加载模型跑完。"""
import os, glob, torch, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
SRC = ROOT / "data_store/stage3/xview2_E1_real_only/train"
LORA = ROOT / "models/train/flux2_bda_overnight/epoch-1.safetensors"
COL = {1:(60,180,75), 2:(255,225,25), 3:(245,130,48), 4:(230,25,75)}
PROMPT = "aerial satellite image after a natural disaster, damaged and destroyed buildings"
OUT = ROOT / "outputs/flux2_probe"; (OUT/"cond").mkdir(parents=True, exist_ok=True); (OUT/"gen").mkdir(exist_ok=True)

# 选建筑像素最多的瓦片(用eval集里的stem)
evstems = [p.stem for p in (ROOT/"data_store/flux2_bda/eval/pre").glob("*.png")]
def barea(st):
    lp = SRC/"targets"/f"{st}_post_disaster_target.png"
    if not lp.exists(): return 0
    lab = np.asarray(Image.open(lp).convert("L").resize((1024,1024),Image.NEAREST))
    return int((lab>=1).sum())
stems = sorted(evstems, key=barea, reverse=True)[:4]
print("探针瓦片:", stems, flush=True)

pipe = Flux2ImagePipeline.from_pretrained(
    torch_dtype=torch.bfloat16, device="cuda",
    model_configs=[
        ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B", origin_file_pattern="text_encoder/*.safetensors"),
        ModelConfig(model_id="black-forest-labs/FLUX.2-klein-base-4B", origin_file_pattern="transformer/*.safetensors"),
        ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id="black-forest-labs/FLUX.2-klein-base-4B", origin_file_pattern="tokenizer/"),
)
pipe.load_lora(pipe.dit, str(LORA)); print("loaded epoch1 LoRA", flush=True)

for st in stems:
    pre = np.asarray(Image.open(SRC/"images"/f"{st}_pre_disaster.png").convert("RGB").resize((1024,1024))).astype(np.float32)
    lab = np.asarray(Image.open(SRC/"targets"/f"{st}_post_disaster_target.png").convert("L").resize((1024,1024),Image.NEAREST))
    build = (lab>=1)[...,None]
    for lvl in [1,2,3,4]:
        mcol = pre.copy(); c = np.array(COL[lvl],np.float32)
        fused = np.where(build, 0.55*pre + 0.45*c, pre).astype(np.uint8)
        Image.fromarray(fused).save(OUT/"cond"/f"{st}_L{lvl}.png")
        cond = Image.fromarray(fused).resize((512,512))
        img = pipe(prompt=PROMPT, edit_image=[cond], seed=0, height=512, width=512,
                   num_inference_steps=40, cfg_scale=4)
        img.save(OUT/"gen"/f"{st}_L{lvl}.png")
        print(f"  {st} L{lvl} done", flush=True)

# 蒙太奇: 每行一瓦片: pre | 建筑轮廓(全红标注) | genL1 | genL2 | genL3 | genL4
labs = ["pre","building footprint","gen L1 (minor,green)","gen L2 (major,yellow)","gen L3 (severe,orange)","gen L4 (destroyed,red)"]
cv = Image.new("RGB",(6*256, len(stems)*256+24),"white"); d=ImageDraw.Draw(cv)
for c,l in enumerate(labs): d.text((c*256+6,6),l,fill="black")
for r,st in enumerate(stems):
    pre = Image.open(SRC/"images"/f"{st}_pre_disaster.png").convert("RGB").resize((256,256))
    foot = Image.open(OUT/"cond"/f"{st}_L4.png").convert("RGB").resize((256,256))
    cv.paste(pre,(0,24+r*256)); cv.paste(foot,(256,24+r*256))
    for i,lvl in enumerate([1,2,3,4]):
        cv.paste(Image.open(OUT/"gen"/f"{st}_L{lvl}.png").convert("RGB").resize((256,256)),((2+i)*256,24+r*256))
cv.save(OUT/"probe_levels.png"); print("saved", OUT/"probe_levels.png", flush=True)
