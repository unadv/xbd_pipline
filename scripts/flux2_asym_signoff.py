#!/usr/bin/env python3
"""机制收官第二签: 从 round-4 checkpoint 出四象限非对称定位图。
单象限证不了空间对应(可能是构图先验); 四象限(TL/TR/BL/BR 各放 destroyed)看损毁是否跟象限走,
才真正验证展平顺序 + crop 对齐链。落象限=签字; 转置=rearrange错排; 弥散=通路问题。"""
import sys, json, os
sys.path.insert(0,"/media/csudxy504/zl/DiffSynth-Studio/examples/flux2/model_training")
sys.path.insert(0,"/media/csudxy504/zl/xbd_pipeline_v4/scripts")
import numpy as np, torch
from PIL import Image
from train import Flux2ImageTrainingModule
ROOT="/media/csudxy504/zl/xbd_pipeline_v4"; OUT=f"{ROOT}/outputs/flux2_mask_only_v4"
GENERIC_PROMPT="post-disaster satellite image"

B="/media/csudxy504/zl/DiffSynth-Studio/models/black-forest-labs"
TE=[f"{B}/FLUX.2-klein-4B/text_encoder/model-0000{i}-of-00002.safetensors" for i in (1,2)]
m=Flux2ImageTrainingModule(model_paths=json.dumps([TE,f"{B}/FLUX.2-klein-base-4B/transformer/diffusion_pytorch_model.safetensors",f"{B}/FLUX.2-klein-4B/vae/diffusion_pytorch_model.safetensors"]),
    tokenizer_path=f"{B}/FLUX.2-klein-4B/tokenizer", trainable_models=None, lora_base_model="dit",
    lora_target_modules=open("/tmp/flux2_tgt.txt").read().strip(), lora_rank=64,
    use_gradient_checkpointing=True, extra_inputs="mask", fp8_models="dit", task="sft", device="cuda")
dit=m.pipe.dit

# ---- 载入 round-4 训练权重(209 tensors: LoRA + mask 通路)----
sd=torch.load(f"{OUT}/ckpt.pt", map_location="cpu")["state"]
named=dict(dit.named_parameters()); loaded=0; miss=[]
with torch.no_grad():
    for n,v in sd.items():
        if n in named: named[n].copy_(v.to(named[n].dtype).to(named[n].device)); loaded+=1
        else: miss.append(n)
print(f"loaded {loaded}/{len(sd)} (miss {len(miss)}: {miss[:3]})",flush=True)
assert loaded==len(sd), "checkpoint 参数名对不上!"
m.eval()

# ---- 四象限 + 全零对照 ----
def block_mask(q):
    a=np.zeros((512,512),np.uint8)
    if q=="TL": a[:220,:220]=4
    elif q=="TR": a[:220,292:]=4
    elif q=="BL": a[292:,:220]=4
    elif q=="BR": a[292:,292:]=4
    return a
quads=["TL","TR","BL","BR"]; imgs={}
for q in quads:
    a=block_mask(q)
    oh=torch.nn.functional.one_hot(torch.from_numpy(a).long(),5).permute(2,0,1).float().unsqueeze(0).to(m.pipe.device,m.pipe.torch_dtype)
    img=m.pipe(prompt=GENERIC_PROMPT, mask=oh, height=512,width=512,num_inference_steps=28,cfg_scale=3,seed=0)
    imgs[q]=img; img.save(f"{OUT}/asym_{q}.png")
    print(f"saved asym_{q}.png",flush=True)

# ---- 拼 4 象限 panel(上排图, 下排对应 mask)----
panel=Image.new("RGB",(512*4,512*2),(255,255,255))
for i,q in enumerate(quads):
    panel.paste(imgs[q].resize((512,512)),(512*i,0))
    mk=Image.fromarray((block_mask(q)*60).astype(np.uint8)).convert("RGB")
    panel.paste(mk,(512*i,512))
panel.save(f"{OUT}/asym_panel.png")
print(f"saved {OUT}/asym_panel.png (上=生成 下=mask, 损毁应跟象限走)",flush=True)
print("ASYM-SIGNOFF-DONE",flush=True)
