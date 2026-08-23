#!/usr/bin/env python3
"""FLUX融合合成 for few-shot 存在性判别: 复用gen_fewshot_synth的pool/mask采样(无泄漏),
但生成器换成 FLUX融合版(彩色叠加条件, 24390 ckpt, cfg4)。为1%事件的pool生成N张synth。
用法: gen_fewshot_flux.py <N_total>"""
import sys, os, random, glob
from pathlib import Path
import numpy as np, torch
from PIL import Image
from scipy import ndimage
from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig
ROOT=Path("/media/csudxy504/zl/xbd_pipeline_v4")
SRC=ROOT/"data_store/stage3/xview2_E1_real_only/train"
LORA=ROOT/"models/train/flux2_tier3_cont/step-8000.safetensors"  # 融合24390峰值
N_TOTAL=int(sys.argv[1]) if len(sys.argv)>1 else 120
OUT=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/"data_store/stage3/fewshot_flux_g1/synth_flux"  # 输出目录(多比例)
(OUT/"images").mkdir(parents=True,exist_ok=True); (OUT/"targets").mkdir(parents=True,exist_ok=True)
COL={0:(0,0,0),1:(60,180,75),2:(255,225,25),3:(245,130,48),4:(230,25,75)}
INTENSITY=[0.1,0.3,0.3,0.3]; PROMPT="aerial satellite image after a natural disaster"
# 1%split的事件(与89 real同事件, 保证公平)
EVENTS=sorted(set(Path(p).name.split('_0')[0] for p in glob.glob(f"{ROOT}/data_store/stage3/xview2_G1_real_1pct/train/images/*_post_disaster.png")))
print(f"事件({len(EVENTS)}): {EVENTS[:6]}...",flush=True)

pipe=Flux2ImagePipeline.from_pretrained(torch_dtype=torch.bfloat16,device="cuda",model_configs=[
    ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B",origin_file_pattern="text_encoder/*.safetensors"),
    ModelConfig(model_id="black-forest-labs/FLUX.2-klein-base-4B",origin_file_pattern="transformer/*.safetensors"),
    ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B",origin_file_pattern="vae/diffusion_pytorch_model.safetensors")],
    tokenizer_config=ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B",origin_file_pattern="tokenizer/"))
pipe.load_lora(pipe.dit,str(LORA)); print("loaded fused-24390",flush=True)

# 每事件 pool(复现 prepare_fewshot 的 Random(2026) 切分, 取后50%=pool, 无泄漏)
def pool_of(ev):
    stems=sorted(p.name.replace("_post_disaster_target.png","") for p in (SRC/"targets").glob(f"{ev}_*_post_disaster_target.png"))
    random.Random(2026).shuffle(stems); return stems[len(stems)//2:]
pools={ev:pool_of(ev) for ev in EVENTS}; pools={k:v for k,v in pools.items() if v}
rng=np.random.default_rng(2026); made=0; evs=list(pools.keys()); ei=0; idx={e:0 for e in evs}
while made<N_TOTAL and evs:
    ev=evs[ei%len(evs)]; ei+=1; pl=pools[ev]
    stem=pl[idx[ev]%len(pl)]; idx[ev]+=1
    pt=SRC/"targets"/f"{stem}_pre_disaster_target.png"
    if not pt.exists(): continue
    pre_t=np.asarray(Image.open(pt).convert("L").resize((1024,1024),Image.NEAREST)); bld=pre_t>0
    if not bld.any(): continue
    comp,n=ndimage.label(bld); lab=np.zeros((1024,1024),np.uint8)
    for c in range(1,n+1): lab[comp==c]=rng.choice([1,2,3,4],p=INTENSITY)  # 每栋一色
    pre=np.asarray(Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").resize((1024,1024))).astype(np.float32)
    mcol=np.zeros((1024,1024,3),np.uint8)
    for lv,c in COL.items(): mcol[lab==lv]=c
    b=(mcol.sum(2)>10)[...,None]
    fused=Image.fromarray(np.where(b,0.55*pre+0.45*mcol,pre).astype(np.uint8)).resize((512,512))
    post=pipe(prompt=PROMPT,edit_image=[fused],seed=made,height=512,width=512,num_inference_steps=20,cfg_scale=4).resize((1024,1024))
    name=f"{stem}_flux{made:04d}"
    Image.open(SRC/"images"/f"{stem}_pre_disaster.png").convert("RGB").save(OUT/"images"/f"{name}_pre_disaster.png")
    post.save(OUT/"images"/f"{name}_post_disaster.png")
    Image.open(pt).save(OUT/"targets"/f"{name}_pre_disaster_target.png")
    Image.fromarray(lab).save(OUT/"targets"/f"{name}_post_disaster_target.png")
    made+=1
    if made%30==0: print(f"  {made}/{N_TOTAL}",flush=True)
print(f"FEWSHOT-FLUX-DONE synth={made} -> {OUT}",flush=True)
