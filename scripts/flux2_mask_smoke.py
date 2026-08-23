#!/usr/bin/env python3
"""生成路径烟测(mask 第三条调用路径): 单步 forward 打印损毁区注入 norm, 不出图。
目的=验证推理侧 mask 没被静默丢弃。CPU 跑, 训练一秒不停。
非零且 ~0.4 量级 = 链路通。用法: flux2_mask_smoke.py <ckpt.pt> [tile_stem] [cpu|cuda]"""
import sys, os, json
sys.path.insert(0,"/media/csudxy504/zl/DiffSynth-Studio/examples/flux2/model_training")
sys.path.insert(0,"/media/csudxy504/zl/xbd_pipeline_v4/scripts")
import numpy as np, torch
from PIL import Image
from scipy.ndimage import label
from train import Flux2ImageTrainingModule
from flux2_mask_operator import MaskCropResizeOneHot
ROOT="/media/csudxy504/zl/xbd_pipeline_v4"; E1=f"{ROOT}/data_store/stage3/xview2_E1_real_only/train"
CKPT=sys.argv[1]; STEM=sys.argv[2] if len(sys.argv)>2 else "moore-tornado_00000051"
DEV=sys.argv[3] if len(sys.argv)>3 else "cpu"
DT=torch.float32 if DEV=="cpu" else torch.bfloat16  # CPU bf16 算子有坑, 用 fp32

# ---- 逐建筑实例采样 [0.1,0.3,0.3,0.3](整栋一色)----
tgt=np.array(Image.open(f"{E1}/targets/{STEM}_post_disaster_target.png").resize((512,512),Image.NEAREST))
lab,n=label(tgt>0); rng=np.random.default_rng(0); mk=np.zeros((512,512),np.uint8)
for inst in range(1,n+1): mk[lab==inst]=rng.choice([1,2,3,4],p=[0.1,0.3,0.3,0.3])
print(f"[smoke] tile={STEM} 实例数={n} 等级px分布={np.bincount(mk[mk>0],minlength=5)[1:].tolist()} dev={DEV} dt={DT}",flush=True)
oh=torch.nn.functional.one_hot(torch.from_numpy(mk).long(),5).permute(2,0,1).float()  # (5,512,512), extra_input 传张量

# ---- 加载(CPU/fp32) + 按名载入 ckpt ----
B="/media/csudxy504/zl/DiffSynth-Studio/models/black-forest-labs"
TE=[f"{B}/FLUX.2-klein-4B/text_encoder/model-0000{i}-of-00002.safetensors" for i in (1,2)]
m=Flux2ImageTrainingModule(model_paths=json.dumps([TE,f"{B}/FLUX.2-klein-base-4B/transformer/diffusion_pytorch_model.safetensors",f"{B}/FLUX.2-klein-4B/vae/diffusion_pytorch_model.safetensors"]),
    tokenizer_path=f"{B}/FLUX.2-klein-4B/tokenizer", trainable_models=None, lora_base_model="dit",
    lora_target_modules=open("/tmp/flux2_tgt.txt").read().strip(), lora_rank=64,
    use_gradient_checkpointing=False, extra_inputs="edit_image,mask", fp8_models=None, task="sft",
    device=DEV)  # 构造器硬编码 bf16
if DEV=="cpu":  # CPU 无原生 bf16 指令 -> 走仿真极慢; 转 fp32 用原生 SIMD, 快数倍且数值稳
    cast=[]
    for nm in ("dit","text_encoder","text_encoder_qwen3","vae"):
        mod=getattr(m.pipe,nm,None)
        if mod is not None: mod.float(); cast.append(nm)
    m.pipe.torch_dtype=torch.float32
    print(f"[smoke] CPU: 转 fp32 的模块={cast}(避 bf16-CPU 仿真慢)",flush=True)
dit=m.pipe.dit
sd=torch.load(CKPT,map_location="cpu",weights_only=False)["state"]; named=dict(dit.named_parameters()); loaded=0
with torch.no_grad():
    for k,v in sd.items():
        if k in named: named[k].copy_(v.to(named[k].dtype).to(named[k].device)); loaded+=1
assert loaded==len(sd), f"按名载入不全 {loaded}/{len(sd)}"
print(f"[smoke] 载入 {os.path.basename(CKPT)} -> {loaded}/{len(sd)} tensors",flush=True); m.eval()

# ---- 固定 t-grid 前向(同 v4, 避随机高 t 压扁比值)+ 读注入 norm ----
data={"image":Image.open(f"{E1}/images/{STEM}_post_disaster.png").convert("RGB").resize((512,512)),
      "edit_image":Image.open(f"{E1}/images/{STEM}_pre_disaster.png").convert("RGB").resize((512,512)),
      "mask":oh, "prompt":"aerial satellite image after a tornado"}
inp=m.transfer_data_to_device(m.get_pipeline_inputs(data), m.pipe.device, m.pipe.torch_dtype)
for unit in m.pipe.units: inp=m.pipe.unit_runner(unit, m.pipe, *inp)
shared,posi,_=inp; S={**shared,**posi}; sch=m.pipe.scheduler
sch.set_timesteps(1000, dynamic_shift_len=32*32)
models={n:getattr(m.pipe,n) for n in m.pipe.in_iteration_models}
il=S["input_latents"]; torch.manual_seed(0); noise=torch.randn_like(il)
rs=[]
for ti in [int(x) for x in np.linspace(50,950,5)]:  # 固定 5 点 t-grid
    t=sch.timesteps[ti].unsqueeze(0).to(il.dtype).to(il.device); lat=sch.add_noise(il,noise,t)
    S2={**S,"latents":lat,"mask":S["mask"],"timestep":t}
    dit._dbg=True
    with torch.no_grad(): _=m.pipe.model_fn(**models,**{k:v for k,v in S2.items() if k not in models})
    dit._dbg=False
    inj=dit._dbg_inj.float(); bb=dit._dbg_bb.float(); mkt=dit._dbg_mask.float(); mf=dit._dbg_mask_feat.float()
    dmg=(mkt[:,2:].sum(1)>0); Bn,H,W=dmg.shape
    dtok=dmg.reshape(Bn,H//16,16,W//16,16).any(4).any(2).reshape(Bn,-1)
    inn=inj.norm(dim=-1); bbn=bb.norm(dim=-1); mfn=mf.norm(dim=-1); sel=dtok[:,:inn.shape[1]]
    rd=(inn[sel].mean()/bbn[sel].mean()).item() if sel.any() else float("nan")
    inj_raw=inn[sel].mean().item(); bb_raw=bbn[sel].mean().item(); mf_raw=mfn[sel[:,:mfn.shape[1]]].mean().item()
    rs.append((rd,inj_raw,bb_raw,mf_raw))
    print(f"  t_idx={ti}: 注入/主干={rd:.4f} | ‖inj‖={inj_raw:.3f} ‖bb‖={bb_raw:.2f} ‖mask_feat‖={mf_raw:.3f}",flush=True)
r_dmg=float(np.mean([r[0] for r in rs])); mf_mean=float(np.mean([r[3] for r in rs])); inj_mean=float(np.mean([r[1] for r in rs]))
print(f"[smoke] 损毁区: 注入/主干={r_dmg:.4f} | ‖inj‖均={inj_mean:.3f} ‖mask_feat‖均={mf_mean:.3f}",flush=True)
diag=("encoder萎缩(mask_feat→0)" if mf_mean<0.3 else ("proj正交/缩小(mask_feat健康但inj小)" if inj_mean<0.5 else "正常"))
print(f"[smoke] 分辨: {diag}  [mask_feat健康>~1, inj承重需>~主干量级]",flush=True)
print(f"[smoke] 判读: {'✓ mask 承重' if r_dmg>0.15 else '⚠ 注入偏弱'} (mask_proj权重已训; 看 2k→4k 比值是否在爬)",flush=True)
print("SMOKE-DONE",flush=True)
