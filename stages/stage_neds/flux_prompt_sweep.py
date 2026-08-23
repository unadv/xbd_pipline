#!/usr/bin/env python3
"""FLUX 文本理解测试:同图同 mask,换不同灾害 prompt,看输出是否随文本变化。"""
import torch, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
from diffusers import FluxFillPipeline, FluxTransformer2DModel, AutoencoderKL, FlowMatchEulerDiscreteScheduler
from transformers import T5EncoderModel, CLIPTextModel, CLIPTokenizer, T5TokenizerFast

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
NF4 = ROOT/"weights/flux_fill_nf4"; BASE = ROOT/"weights/flux_dev_base"; dt = torch.bfloat16
PRE = "/tmp/ebd_sample/EARTHQUAKE-TURKEY_000042_pre_disaster.png"

transformer = FluxTransformer2DModel.from_pretrained(NF4, subfolder="transformer", torch_dtype=dt)
text_encoder_2 = T5EncoderModel.from_pretrained(NF4, subfolder="text_encoder_2", torch_dtype=dt)
vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", torch_dtype=dt).to("cuda")
text_encoder = CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder", torch_dtype=dt).to("cuda")
tokenizer = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
tokenizer_2 = T5TokenizerFast.from_pretrained(BASE, subfolder="tokenizer_2")
scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(BASE, subfolder="scheduler")
pipe = FluxFillPipeline(scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
                        text_encoder_2=text_encoder_2, tokenizer_2=tokenizer_2, transformer=transformer)
print("✅ ready", flush=True)

W=H=512
pre = Image.open(PRE).convert("RGB").resize((W,H))
m=np.zeros((H,W),np.uint8); m[120:400,120:400]=255; mask=Image.fromarray(m)

PROMPTS = {
 "1_intact":    "aerial satellite top-down view of intact undamaged residential buildings with red tile roofs",
 "2_earthquake":"aerial satellite top-down view of collapsed destroyed buildings after a major earthquake, rubble and debris",
 "3_flood":     "aerial satellite top-down view of buildings submerged and surrounded by brown muddy flood water",
 "4_wildfire":  "aerial satellite top-down view of buildings burned and scorched black by wildfire, ash and charred ground",
}
def label(arr,txt):
    im=Image.fromarray(arr.copy()); d=ImageDraw.Draw(im)
    d.rectangle([0,0,W,18],fill=(0,0,0)); d.text((3,3),txt,fill=(255,255,0)); return np.asarray(im)

cols=[label(np.asarray(pre),"PRE")]
for k,p in PROMPTS.items():
    print("生成",k,flush=True)
    out=pipe(prompt=p, image=pre, mask_image=mask, height=H,width=W,
             num_inference_steps=30, guidance_scale=30.0,
             generator=torch.Generator("cuda").manual_seed(0)).images[0]
    cols.append(label(np.asarray(out.resize((W,H))), k))
Image.fromarray(np.concatenate(cols,axis=1)).save(ROOT/"data_store/stage3/_copypaste/flux_prompt_sweep.png")
print("✅ saved flux_prompt_sweep.png", flush=True)
