#!/usr/bin/env python3
"""用 FLUX.2-klein-base-4B + 训好的 edit LoRA,从"融合条件图(pre+彩色分级mask)"生成灾后图。
每个 checkpoint 独立进程加载(干净 LoRA,不叠加)。
用法: python flux2_gen.py <name> <lora_path_or_none> [n]
读 data_store/flux2_bda/eval/fused/*.png 作条件 -> outputs/flux2_eval/<name>/<stem>.png
"""
import sys, os, torch
from pathlib import Path
from PIL import Image
from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
name = sys.argv[1]
lora = sys.argv[2]                       # 路径 或 "none"(基线)
N = int(sys.argv[3]) if len(sys.argv) > 3 else 100
PROMPT = "aerial satellite image after a natural disaster, damaged and destroyed buildings"

pipe = Flux2ImagePipeline.from_pretrained(
    torch_dtype=torch.bfloat16, device="cuda",
    model_configs=[
        ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B", origin_file_pattern="text_encoder/*.safetensors"),
        ModelConfig(model_id="black-forest-labs/FLUX.2-klein-base-4B", origin_file_pattern="transformer/*.safetensors"),
        ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id="black-forest-labs/FLUX.2-klein-base-4B", origin_file_pattern="tokenizer/"),
)
if lora != "none":
    pipe.load_lora(pipe.dit, lora)
    print(f"[{name}] loaded LoRA: {lora}", flush=True)
else:
    print(f"[{name}] baseline (no LoRA)", flush=True)

fused = sorted((ROOT / "data_store/flux2_bda/eval/fused").glob("*.png"))[:N]
outdir = ROOT / f"outputs/flux2_eval/{name}"
outdir.mkdir(parents=True, exist_ok=True)
for i, fp in enumerate(fused):
    cond = Image.open(fp).convert("RGB").resize((512, 512))
    img = pipe(prompt=PROMPT, edit_image=[cond], seed=0, height=512, width=512,
               num_inference_steps=40, cfg_scale=4)
    img.save(outdir / fp.name)
    if (i + 1) % 20 == 0:
        print(f"  {name}: {i+1}/{len(fused)}", flush=True)
print(f"[{name}] done -> {outdir}", flush=True)
