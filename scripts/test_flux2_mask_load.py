#!/usr/bin/env python3
"""回归测试:FLUX.2 mask 模块加载路径 —— resume 不擦权重 / fresh 保持零初始化 / partial 报错。
运行: python scripts/test_flux2_mask_load.py  (需 zimage env,~10s)"""
import sys; sys.path.insert(0,"/media/csudxy504/zl/DiffSynth-Studio")
import torch, torch.nn as nn
from diffsynth.models.flux2_dit import Flux2DiT
CFG=dict(patch_size=1,in_channels=16,num_layers=1,num_single_layers=1,attention_head_dim=8,
         num_attention_heads=2,joint_attention_dim=64,timestep_guidance_channels=256,guidance_embeds=False)
def load_via_meta(sd):
    with torch.device("meta"): m=Flux2DiT(**CFG)
    m.load_state_dict(sd, assign=True); return m
def test():
    m=Flux2DiT(**CFG); nn.init.normal_(m.mask_proj.weight,std=0.1)
    tn=m.mask_proj.weight.norm().item(); sd=m.state_dict()
    assert abs(load_via_meta(sd).mask_proj.weight.norm().item()-tn)<1e-3, "RESUME: 权重被擦!"
    sdf={k:v for k,v in sd.items() if not k.startswith(("mask_encoder","mask_proj"))}
    assert load_via_meta(sdf).mask_proj.weight.norm().item()<1e-6, "FRESH: 非零初始化!"
    try: load_via_meta({k:v for k,v in sd.items() if k!="mask_proj.weight"}); raise RuntimeError("PARTIAL 应 raise")
    except AssertionError: pass
    print("✓ mask 加载路径回归测试通过 (resume/fresh/partial)")
if __name__=="__main__": test()
