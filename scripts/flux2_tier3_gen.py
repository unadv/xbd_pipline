#!/usr/bin/env python3
"""从 tier3 留出集(fused+prompt)用指定 checkpoint 生成灾后图。
用法: flux2_tier3_gen.py <name> <lora_or_none>"""
import sys, csv, torch
from pathlib import Path
from PIL import Image
from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig
ROOT=Path("/media/csudxy504/zl/xbd_pipeline_v4")
name=sys.argv[1]; lora=sys.argv[2]
pipe=Flux2ImagePipeline.from_pretrained(torch_dtype=torch.bfloat16,device="cuda",model_configs=[
    ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B",origin_file_pattern="text_encoder/*.safetensors"),
    ModelConfig(model_id="black-forest-labs/FLUX.2-klein-base-4B",origin_file_pattern="transformer/*.safetensors"),
    ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B",origin_file_pattern="vae/diffusion_pytorch_model.safetensors")],
    tokenizer_config=ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B",origin_file_pattern="tokenizer/"))
if lora!="none": pipe.load_lora(pipe.dit,lora); print(f"[{name}] LoRA {lora}",flush=True)
else: print(f"[{name}] baseline",flush=True)
outdir=ROOT/f"outputs/flux2_tier3_eval/{name}"; outdir.mkdir(parents=True,exist_ok=True)
LIM=int(sys.argv[3]) if len(sys.argv)>3 else 40
rows=list(csv.DictReader(open(ROOT/"data_store/flux2_tier3_eval/metadata_eval.csv")))[:LIM]
for i,r in enumerate(rows):
    cond=Image.open(ROOT/"data_store/flux2_tier3_eval"/r["fused"]).convert("RGB").resize((512,512))
    img=pipe(prompt=r["prompt"],edit_image=[cond],seed=0,height=512,width=512,num_inference_steps=28,cfg_scale=4)
    img.save(outdir/f'{r["stem"]}.png')
    if (i+1)%20==0: print(f"  {name}: {i+1}/{len(rows)}",flush=True)
print(f"[{name}] done",flush=True)
