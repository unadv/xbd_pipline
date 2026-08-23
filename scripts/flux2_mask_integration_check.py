#!/usr/bin/env python3
"""④ + 端到端集成检查:真实模型里解冻 mask 模块,单次 forward/backward,
确认整条管线连通 + mask_encoder/mask_proj 梯度真的流。"""
import sys, glob
sys.path.insert(0,"/media/csudxy504/zl/DiffSynth-Studio/examples/flux2/model_training")
sys.path.insert(0,"/media/csudxy504/zl/xbd_pipeline_v4/scripts")
import numpy as np, torch
from PIL import Image
from train import Flux2ImageTrainingModule
from flux2_mask_operator import MaskCropResizeOneHot

# 挑损毁密集瓦片(2,3,4 都有)
SRC="/media/csudxy504/zl/xbd_pipeline_v4/data_store/stage3/xview2_E1_real_only/train"
import os
tile=None; best=None; best_dmg=0
for tp in sorted(glob.glob(f"{SRC}/targets/*_post_disaster_target.png")):
    st=tp.split("/")[-1].replace("_post_disaster_target.png","")
    if not (os.path.exists(f"{SRC}/images/{st}_pre_disaster.png") and os.path.exists(f"{SRC}/images/{st}_post_disaster.png")):
        continue
    a=np.array(Image.open(tp)); dmg=float((a>=2).mean())
    if all((a==c).any() for c in (2,3,4)):   # 三个损毁级都有
        tile=st; break
    if dmg>best_dmg: best_dmg=dmg; best=st    # 兜底: 损毁最多的
tile=tile or best
print(f"损毁密集瓦片: {tile}",flush=True)
assert tile is not None, "没找到含损毁的瓦片"

TGT=open("/tmp/flux2_tgt.txt").read().strip()
import json, os
B="/media/csudxy504/zl/DiffSynth-Studio/models/black-forest-labs"
TE=[f"{B}/FLUX.2-klein-4B/text_encoder/model-00001-of-00002.safetensors",
    f"{B}/FLUX.2-klein-4B/text_encoder/model-00002-of-00002.safetensors"]
TR=f"{B}/FLUX.2-klein-base-4B/transformer/diffusion_pytorch_model.safetensors"
VAE=f"{B}/FLUX.2-klein-4B/vae/diffusion_pytorch_model.safetensors"; TOK=f"{B}/FLUX.2-klein-4B/tokenizer"
# 加载守卫: 启动即断言组件全部本地存在(下错/缺文件 3秒内咬人,而非跑到一半发现 7G 在爬)
for p in TE+[TR,VAE,TOK]: assert os.path.exists(p), f"缺本地组件: {p}"
print("✓ 加载守卫: 5 组件均本地(klein),绕开 modelscope",flush=True)
m=Flux2ImageTrainingModule(
    model_paths=json.dumps([TE, TR, VAE]), tokenizer_path=TOK,
    trainable_models=None, lora_base_model="dit", lora_target_modules=TGT, lora_rank=64,
    use_gradient_checkpointing=True, extra_inputs="edit_image,mask", fp8_models="dit", task="sft", device="cuda")
dit=m.pipe.dit
# ④ 解冻 mask 模块
for mod in (dit.mask_encoder, dit.mask_proj):
    for p in mod.parameters(): p.requires_grad=True
nT=sum(p.requires_grad for p in dit.mask_encoder.parameters())+sum(p.requires_grad for p in dit.mask_proj.parameters())
print(f"④ 解冻: mask 模块可训参数张量数={nT} | dtype={next(dit.mask_proj.parameters()).dtype}",flush=True)

# 构建单样本 data
op=MaskCropResizeOneHot(base_path="",num_classes=5,height=512,width=512,height_division_factor=16,width_division_factor=16,expect_input_size=(1024,1024))
data={"image":Image.open(f"{SRC}/images/{tile}_post_disaster.png").convert("RGB").resize((512,512)),
      "prompt":"aerial satellite image after a wildfire",
      "edit_image":Image.open(f"{SRC}/images/{tile}_pre_disaster.png").convert("RGB").resize((512,512)),
      "mask":op(f"{SRC}/targets/{tile}_post_disaster_target.png")}
print("data 构建完 mask形状",tuple(data["mask"].shape),flush=True)

# 单次 forward + backward
loss=m(data)
loss.backward()
ge=sum((p.grad.norm()**2 for p in dit.mask_encoder.parameters() if p.grad is not None))**0.5
gp=dit.mask_proj.weight.grad.norm().item() if dit.mask_proj.weight.grad is not None else 0
print(f"\n=== 集成检查结果 ===")
print(f"loss={loss.item():.4f} (有限? {torch.isfinite(loss).item()})")
print(f"mask_proj grad_norm={gp:.3e} (应≠0: init时mask_feat≠0驱动)")
print(f"mask_encoder grad_norm={ge:.3e} (init时应=0: mask_proj=0挡住,符合单点零)")
print("→", "✓ 管线连通,loss有限,mask_proj梯度流" if (torch.isfinite(loss) and gp>0) else "✗ 有问题")
