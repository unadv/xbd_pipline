#!/usr/bin/env python3
"""FluxFill 本地组件拼装 + EBD 图 mask 引导损毁生成(不用 cpu_offload,NF4 留 GPU)。"""
import sys, torch, numpy as np
from pathlib import Path
from PIL import Image
from diffusers import FluxFillPipeline, FluxTransformer2DModel, AutoencoderKL, FlowMatchEulerDiscreteScheduler
from transformers import T5EncoderModel, CLIPTextModel, CLIPTokenizer, T5TokenizerFast

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
NF4 = ROOT/"weights/flux_fill_nf4"; BASE = ROOT/"weights/flux_dev_base"; dt = torch.bfloat16
PRE = sys.argv[1]; MASKARG = sys.argv[2]; PROMPT = sys.argv[3]; OUT = sys.argv[4]

print("加载量化 transformer + T5 (NF4)...", flush=True)
transformer = FluxTransformer2DModel.from_pretrained(NF4, subfolder="transformer", torch_dtype=dt)
text_encoder_2 = T5EncoderModel.from_pretrained(NF4, subfolder="text_encoder_2", torch_dtype=dt)
print("  transformer device:", next(transformer.parameters()).device, flush=True)
print("加载基础组件...", flush=True)
vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", torch_dtype=dt).to("cuda")
text_encoder = CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder", torch_dtype=dt).to("cuda")
tokenizer = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
tokenizer_2 = T5TokenizerFast.from_pretrained(BASE, subfolder="tokenizer_2")
scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(BASE, subfolder="scheduler")

pipe = FluxFillPipeline(scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
                        text_encoder_2=text_encoder_2, tokenizer_2=tokenizer_2, transformer=transformer)
# 量化模型若在 CPU 需上 GPU(device_map 方式);否则保持
if next(transformer.parameters()).device.type != "cuda":
    print("  transformer 在 CPU,尝试 .cuda()(bnb)...", flush=True)
    try: transformer.cuda(); text_encoder_2.cuda()
    except Exception as e: print("  move warn:", str(e)[:80], flush=True)
print("✅ pipeline ready. GPU:", round(torch.cuda.memory_allocated()/1e9,2),"GB", flush=True)

# 输入:pre 图 + mask(白=编辑区=建筑)
W=H=512
pre = Image.open(PRE).convert("RGB").resize((W,H))
if MASKARG=="center":  # 简易:中心建筑区方块 mask
    m=np.zeros((H,W),np.uint8); m[120:400,120:400]=255; mask=Image.fromarray(m)
else:
    mask=Image.open(MASKARG).convert("L").resize((W,H),Image.NEAREST)

print("生成中(30步)...", flush=True)
out = pipe(prompt=PROMPT, image=pre, mask_image=mask, height=H, width=W,
           num_inference_steps=30, guidance_scale=30.0,
           generator=torch.Generator("cuda").manual_seed(0)).images[0]
# 拼 pre | mask | flux
m3=mask.convert("RGB")
montage=Image.fromarray(np.concatenate([np.asarray(pre),np.asarray(m3),np.asarray(out.resize((W,H)))],axis=1))
montage.save(OUT)
print("✅ saved", OUT, flush=True)
