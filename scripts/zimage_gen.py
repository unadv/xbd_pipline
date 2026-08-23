#!/usr/bin/env python3
"""用 Z-Image-Turbo + 训好的 LoRA 生成 N 张灾后图(给 FID 收敛评测用)。
每次只加载一个 checkpoint(独立进程=干净 LoRA,不叠加)。
用法: python zimage_gen.py <name> <lora_path_or_none> <n>
"""
import sys, os, torch
os.chdir("/media/csudxy504/zl/DiffSynth-Studio")   # DiffSynth 按 CWD/models 找缓存,固定到已下载处
from pathlib import Path
from diffsynth.pipelines.z_image import ZImagePipeline, ModelConfig

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
name = sys.argv[1]
lora = sys.argv[2]            # 路径 或 "none"(基线)
N = int(sys.argv[3]) if len(sys.argv) > 3 else 80
PROMPT = "aerial satellite image after a natural disaster, damaged and destroyed buildings"

pipe = ZImagePipeline.from_pretrained(
    torch_dtype=torch.bfloat16, device="cuda",
    model_configs=[
        ModelConfig(model_id="Tongyi-MAI/Z-Image", origin_file_pattern="transformer/*.safetensors"),
        ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="text_encoder/*.safetensors"),
        ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="tokenizer/"),
)
if lora != "none":
    pipe.load_lora(pipe.dit, lora)
    print(f"[{name}] loaded LoRA: {lora}", flush=True)
else:
    print(f"[{name}] baseline (no LoRA)", flush=True)

outdir = ROOT / f"outputs/zimage_eval/{name}"
outdir.mkdir(parents=True, exist_ok=True)
for i in range(N):
    img = pipe(prompt=PROMPT, seed=i, rand_device="cuda", height=512, width=512, num_inference_steps=30, cfg_scale=4)
    img.save(outdir / f"{i:04d}.png")
    if (i + 1) % 20 == 0:
        print(f"  {name}: {i+1}/{N}", flush=True)
print(f"[{name}] done -> {outdir}", flush=True)
