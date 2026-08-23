#!/usr/bin/env python3
"""从本地组件拼装 FluxFillPipeline(NF4 transformer+T5 + FLUX.1-dev 的 vae/clip/tokenizer),
不触发 24GB 下载。先验证能否在 3090 上加载。"""
import torch
from pathlib import Path
from diffusers import FluxFillPipeline, FluxTransformer2DModel, AutoencoderKL
from diffusers import FlowMatchEulerDiscreteScheduler
from transformers import T5EncoderModel, CLIPTextModel, CLIPTokenizer, T5TokenizerFast

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
NF4 = ROOT / "weights/flux_fill_nf4"
BASE = ROOT / "weights/flux_dev_base"
dt = torch.bfloat16

print("加载 NF4 transformer ...", flush=True)
transformer = FluxTransformer2DModel.from_pretrained(NF4, subfolder="transformer", torch_dtype=dt)
print("加载 NF4 T5 (text_encoder_2) ...", flush=True)
text_encoder_2 = T5EncoderModel.from_pretrained(NF4, subfolder="text_encoder_2", torch_dtype=dt)
print("加载基础组件 vae/clip/tokenizer/scheduler ...", flush=True)
vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", torch_dtype=dt)
text_encoder = CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder", torch_dtype=dt)
tokenizer = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
tokenizer_2 = T5TokenizerFast.from_pretrained(BASE, subfolder="tokenizer_2")
scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(BASE, subfolder="scheduler")

print("构建 FluxFillPipeline ...", flush=True)
pipe = FluxFillPipeline(
    scheduler=scheduler, vae=vae,
    text_encoder=text_encoder, tokenizer=tokenizer,
    text_encoder_2=text_encoder_2, tokenizer_2=tokenizer_2,
    transformer=transformer,
)
pipe.enable_model_cpu_offload()
print("✅ FluxFillPipeline 加载成功,CPU offload 已启用", flush=True)
print("GPU mem:", round(torch.cuda.memory_allocated()/1e9, 2), "GB", flush=True)
