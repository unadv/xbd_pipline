#!/usr/bin/env python3
"""参数化融合合成生成: 任意融合LoRA + 融合彩色叠加条件 -> Turkey synth。
用法: build_fused_synth.py <lora.safetensors> <out_dir>  (SRC=synth_neds同批pre+mask, 只换生成器)"""
import sys, glob, shutil, torch, numpy as np, os
from pathlib import Path
from PIL import Image
from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig
ROOT=Path("/media/csudxy504/zl/xbd_pipeline_v4")
SRC=ROOT/"data_store/stage3/fewshot/EARTHQUAKE-TURKEY/synth_neds"
LORA=Path(sys.argv[1]); OUT=Path(sys.argv[2])
CFG=float(os.environ.get("CFG",4)); STEPS=int(os.environ.get("STEPS",20))  # 多样性杠杆: CFG/步数
for s in ["images","targets"]: (OUT/s).mkdir(parents=True,exist_ok=True)
COL={0:(0,0,0),1:(60,180,75),2:(255,225,25),3:(245,130,48),4:(230,25,75)}
PROMPT="aerial satellite image of Turkey after an earthquake"
pipe=Flux2ImagePipeline.from_pretrained(torch_dtype=torch.bfloat16,device="cuda",model_configs=[
    ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B",origin_file_pattern="text_encoder/*.safetensors"),
    ModelConfig(model_id="black-forest-labs/FLUX.2-klein-base-4B",origin_file_pattern="transformer/*.safetensors"),
    ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B",origin_file_pattern="vae/diffusion_pytorch_model.safetensors")],
    tokenizer_config=ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B",origin_file_pattern="tokenizer/"))
pipe.load_lora(pipe.dit,str(LORA)); print(f"loaded {LORA.name}",flush=True)
pres=sorted(glob.glob(f"{SRC}/images/*_pre_disaster.png"))
print(f"{len(pres)} 瓦片 -> {OUT}",flush=True)
for i,pp in enumerate(pres):
    stem=Path(pp).name.replace("_pre_disaster.png","")
    mp=SRC/"targets"/f"{stem}_post_disaster_target.png"
    if not mp.exists(): continue
    pre=np.asarray(Image.open(pp).convert("RGB").resize((1024,1024))).astype(np.float32)
    lab=np.asarray(Image.open(mp).convert("L").resize((1024,1024),Image.NEAREST))
    mcol=np.zeros((1024,1024,3),np.uint8)
    for lv,c in COL.items(): mcol[lab==lv]=c
    build=(mcol.sum(2)>10)[...,None]
    fused=Image.fromarray(np.where(build,0.55*pre+0.45*mcol,pre).astype(np.uint8)).resize((512,512))
    post=pipe(prompt=PROMPT,edit_image=[fused],seed=0,height=512,width=512,num_inference_steps=STEPS,cfg_scale=CFG).resize((1024,1024))
    post.save(OUT/"images"/f"{stem}_post_disaster.png")
    shutil.copy(pp, OUT/"images"/f"{stem}_pre_disaster.png")
    for t in ["post_disaster_target","pre_disaster_target"]:
        s=SRC/"targets"/f"{stem}_{t}.png"
        if s.exists(): shutil.copy(s, OUT/"targets"/f"{stem}_{t}.png")
    if (i+1)%40==0: print(f"  {i+1}/{len(pres)}",flush=True)
print("FUSED-SYNTH-DONE",flush=True)
