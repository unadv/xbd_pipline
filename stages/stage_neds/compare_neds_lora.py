#!/usr/bin/env python3
"""步骤1:冻结 NeDS vs 适配 NeDS 在 pool 瓦片上的生成对比(同 pre+真实mask+同seed)。
montage 每行: pre | 真实post | 冻结生成 | 适配生成。看适配是否把外观拉向目标域。
用法: python compare_neds_lora.py --event santa-rosa-wildfire --lora-dir <dir> --n 4
"""
import argparse, sys, random
from pathlib import Path
import numpy as np, torch
from PIL import Image

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
sys.path.insert(0, str(ROOT/"stages/stage_neds/_official"))
from diffusers import DiffusionPipeline
from neds_diffusers import NeDS
from peft import LoraConfig, inject_adapter_in_model
RES = 512

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", default="santa-rosa-wildfire")
    ap.add_argument("--lora-dir", required=True)
    ap.add_argument("--k", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--event-label", type=int, default=2)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--prompt", default="A satellite image after a natural disaster.")
    return ap.parse_args()

def load_img(p, mode="RGB"):
    return Image.open(p).convert(mode).resize((RES,RES), Image.BICUBIC if mode=="RGB" else Image.NEAREST)
def to_pm1(img):
    a=np.asarray(img).astype(np.float32)/255.0
    return (torch.from_numpy(a).permute(2,0,1).unsqueeze(0)*2-1)
def mask5(lab_img):
    lab=np.asarray(lab_img); lab=np.clip(lab if lab.max()<=4 else np.rint(lab/255.0*4),0,4).astype(np.int64)
    return torch.from_numpy(np.eye(5,dtype=np.float32)[lab].transpose(2,0,1)).unsqueeze(0)

def main():
    a=parse(); dev="cuda"; dt=torch.float32
    src=ROOT/"data_store/stage3/xview2_E1_real_only/train"
    # 复现 pool 切分,排除 k 训练瓦片(无泄漏 + 测泛化非记忆)
    stems=sorted(p.name.replace("_post_disaster_target.png","") for p in (src/"targets").glob(f"{a.event}_*_post_disaster_target.png"))
    random.Random(2026).shuffle(stems); pool=stems[len(stems)//2:]
    kdir=ROOT/f"data_store/stage3/fewshot/{a.event}/k{a.k}_s{a.seed}/targets"
    kset={p.name.replace("_post_disaster_target.png","") for p in kdir.glob("*_post_disaster_target.png")}
    picks=[]
    for s in pool:
        if s in kset: continue
        m=np.asarray(load_img(src/"targets"/f"{s}_pre_disaster_target.png","L"))
        if (m>0).sum()>3000: picks.append(s)
        if len(picks)>=a.n: break

    cn=NeDS.from_pretrained(str(ROOT/"weights/neds/nds_v1_tier3_512_diffusers_bf16"), torch_dtype=dt)
    pipe=DiffusionPipeline.from_pretrained(str(ROOT/"weights/base/stable-diffusion-2-1"),
        custom_pipeline=str(ROOT/"stages/stage_neds/_official/neds_diffusers.py"),
        controlnet=cn, torch_dtype=dt, safety_checker=None, requires_safety_checker=False).to(dev)
    pipe.set_progress_bar_config(disable=True)
    ev=torch.tensor([a.event_label],device=dev,dtype=torch.int64)

    def gen(stem):
        pre=to_pm1(load_img(src/"images"/f"{stem}_pre_disaster.png")).to(dev,dt)
        m=mask5(load_img(src/"targets"/f"{stem}_post_disaster_target.png","L")).to(dev,dt)
        with torch.no_grad():
            return pipe(prompt=a.prompt, negative_prompt="", pre_image=pre, post_mask=m, event_label=ev,
                        num_inference_steps=30, guidance_scale=7.5,
                        generator=torch.Generator(dev).manual_seed(0), height=RES, width=RES).images[0]

    print("== 冻结 NeDS 生成 =="); frozen={s:gen(s) for s in picks}

    # 注入并加载 LoRA -> 适配版
    lcfg=LoraConfig(r=a.rank, lora_alpha=a.rank, target_modules=["to_q","to_k","to_v","to_out.0"], init_lora_weights="gaussian")
    ld=Path(a.lora_dir)
    if (ld/"unet_lora.pt").exists():
        inject_adapter_in_model(lcfg, pipe.unet); print("unet load:", pipe.unet.load_state_dict(torch.load(ld/"unet_lora.pt"), strict=False).unexpected_keys[:2], "...")
    if (ld/"controlnet_lora.pt").exists():
        inject_adapter_in_model(lcfg, pipe.controlnet); pipe.controlnet.load_state_dict(torch.load(ld/"controlnet_lora.pt"), strict=False)
    pipe.unet.eval(); pipe.controlnet.eval()
    print("== 适配 NeDS 生成 =="); adapted={s:gen(s) for s in picks}

    out=ld/"compare_frozen_vs_adapted.png"
    canvas=Image.new("RGB",(RES*4, RES*len(picks)),"white")
    for i,s in enumerate(picks):
        y=i*RES
        canvas.paste(load_img(src/"images"/f"{s}_pre_disaster.png"),(0,y))
        canvas.paste(load_img(src/"images"/f"{s}_post_disaster.png"),(RES,y))
        canvas.paste(frozen[s],(RES*2,y)); canvas.paste(adapted[s],(RES*3,y))
    canvas.save(out)
    print(f"对比图(pre|真实post|冻结|适配) x{len(picks)} -> {out}")

if __name__=="__main__":
    main()
