#!/usr/bin/env python3
"""④ 基础验证:构建训练模块(fp8 挂 dit)→ 解冻 mask 模块 → 打印 dtype 确认 fp8 有没有咬到。"""
import sys
sys.path.insert(0,"/media/csudxy504/zl/DiffSynth-Studio/examples/flux2/model_training")
from train import Flux2ImageTrainingModule
import torch
TGT=open("/tmp/flux2_tgt.txt").read().strip()
m=Flux2ImageTrainingModule(
    model_id_with_origin_paths="black-forest-labs/FLUX.2-klein-4B:text_encoder/*.safetensors,black-forest-labs/FLUX.2-klein-base-4B:transformer/*.safetensors,black-forest-labs/FLUX.2-klein-4B:vae/diffusion_pytorch_model.safetensors",
    tokenizer_path="black-forest-labs/FLUX.2-klein-4B:tokenizer/",
    trainable_models=None, lora_base_model="dit", lora_target_modules=TGT, lora_rank=64,
    use_gradient_checkpointing=True, extra_inputs="edit_image,mask",
    fp8_models="dit", task="sft", device="cuda",
)
dit=m.pipe.dit
print("\n=== mask 模块 dtype(fp8 有没有咬到)===")
for n,p in dit.named_parameters():
    if "mask_" in n: print(f"  {n}: {p.dtype}  requires_grad={p.requires_grad}")
print("\n(若出现 float8_e4m3fn → 被 fp8 卷入,需排除)")
