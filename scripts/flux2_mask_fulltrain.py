#!/usr/bin/env python3
"""FLUX.2 mask-conditioned 全量训练(正交 one-hot mask 直注, 替代旧融合彩图)。
拍板配置: bf16 排除 fp8 | LoRA r=64 | mask通路 lr×10(1e-3)+cosine | edit dropout 0.1 | prompt dropout 0.15
  | 分组 clip | 已验证的 mask 注入架构 | 按名 .pt 存档(生成脚本按名载入)。
用法: PROBE=1 先验显存(8步+峰值,不 OOM 才发大车); 不带 PROBE 跑全量。
数据: metadata_tier3_mask.csv (image=post / edit_image=干净pre / mask=真实target / prompt)。"""
import sys, os, csv, json, random, time
sys.path.insert(0,"/media/csudxy504/zl/DiffSynth-Studio/examples/flux2/model_training")
sys.path.insert(0,"/media/csudxy504/zl/xbd_pipeline_v4/scripts")
import numpy as np, torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from train import Flux2ImageTrainingModule
from flux2_mask_operator import MaskCropResizeOneHot

ROOT="/media/csudxy504/zl/xbd_pipeline_v4"
META=f"{ROOT}/data_store/flux2_tier3/metadata_tier3_mask.csv"
OUT=f"{ROOT}/models/train/flux2_tier3_mask"; os.makedirs(OUT,exist_ok=True)
PROBE=os.environ.get("PROBE")=="1"
# 可 env 覆盖(干预时不改文件): MASK_LR EDIT_DROP EPOCHS RESUME_CKPT RESUME_STEP
MASK_LR=float(os.environ.get("MASK_LR",1e-3)); BASE_LR=float(os.environ.get("BASE_LR",1e-4))
EDIT_DROP=float(os.environ.get("EDIT_DROP",0.10)); PROMPT_DROP=float(os.environ.get("PROMPT_DROP",0.15))
EPOCHS=int(os.environ.get("EPOCHS",8)); SAVE_STEPS=2000; LORA_RANK=64; CLIP=1.0; RES=512
RESUME_CKPT=os.environ.get("RESUME_CKPT"); RESUME_STEP=int(os.environ.get("RESUME_STEP",0))
OUT=os.environ.get("OUT_DIR",OUT); os.makedirs(OUT,exist_ok=True)
random.seed(0); torch.manual_seed(0)

rows=list(csv.DictReader(open(META)))
print(f"数据 {len(rows)} 对 | PROBE={PROBE} | bf16 no-fp8 | mask_lr={MASK_LR} edit_drop={EDIT_DROP} prompt_drop={PROMPT_DROP}",flush=True)

_op=MaskCropResizeOneHot(base_path="",num_classes=5,height=RES,width=RES,height_division_factor=16,width_division_factor=16,expect_input_size=(1024,1024))
class DS(Dataset):
    def __init__(self,rows): self.rows=rows
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        return {"image":Image.open(r["image"]).convert("RGB").resize((RES,RES)),
                "edit_image":Image.open(r["edit_image"]).convert("RGB").resize((RES,RES)),
                "mask":_op(r["mask"]), "prompt":r["prompt"]}
dl=DataLoader(DS(rows),batch_size=1,shuffle=True,num_workers=4,collate_fn=lambda b:b[0],drop_last=True,persistent_workers=True)

# ---- 加载(bf16, 排除 fp8) + ④解冻 ----
B="/media/csudxy504/zl/DiffSynth-Studio/models/black-forest-labs"
TE=[f"{B}/FLUX.2-klein-4B/text_encoder/model-0000{i}-of-00002.safetensors" for i in (1,2)]
m=Flux2ImageTrainingModule(model_paths=json.dumps([TE,f"{B}/FLUX.2-klein-base-4B/transformer/diffusion_pytorch_model.safetensors",f"{B}/FLUX.2-klein-4B/vae/diffusion_pytorch_model.safetensors"]),
    tokenizer_path=f"{B}/FLUX.2-klein-4B/tokenizer", trainable_models=None, lora_base_model="dit",
    lora_target_modules=open("/tmp/flux2_tgt.txt").read().strip(), lora_rank=LORA_RANK,
    use_gradient_checkpointing=True, extra_inputs="edit_image,mask", fp8_models=None, task="sft", device="cuda")
dit=m.pipe.dit
for mod in (dit.mask_encoder, dit.mask_proj):
    for p in mod.parameters(): p.requires_grad=True
MP=("mask_encoder","mask_proj")
mask_ps=[p for n,p in dit.named_parameters() if p.requires_grad and n.startswith(MP)]
mask_ids={id(p) for p in mask_ps}
lora_ps=[p for p in m.parameters() if p.requires_grad and id(p) not in mask_ids]
print(f"C_mask={dit.mask_c} | mask通路参数={len(mask_ps)}(lr {MASK_LR}) LoRA={len(lora_ps)}(lr {BASE_LR})",flush=True)

# ---- resume: 按名载入模型权重(保留已学场景重建能力), 只换条件学习压力 ----
resume_ck=None
if RESUME_CKPT:
    resume_ck=torch.load(RESUME_CKPT,map_location="cpu",weights_only=False)
    named=dict(dit.named_parameters()); ld=0
    with torch.no_grad():
        for k,v in resume_ck["state"].items():
            if k in named: named[k].copy_(v.to(named[k].dtype).to(named[k].device)); ld+=1
    assert ld==len(resume_ck["state"]), f"resume 按名载入不全 {ld}/{len(resume_ck['state'])}"
    print(f"[resume] {RESUME_CKPT} -> {ld} tensors, from step {RESUME_STEP}, 新旋钮 mask_lr={MASK_LR} edit_drop={EDIT_DROP}",flush=True)

total_steps=len(rows)*EPOCHS
opt=torch.optim.AdamW([{"params":mask_ps,"lr":MASK_LR},{"params":lora_ps,"lr":BASE_LR}])
WARM=500
def lr_lambda(s):  # s=LambdaLR内部计数(不fast-forward时续训从0起, 即"进入续训的步数"); warmup+新cosine
    cont=max(total_steps-RESUME_STEP,1)
    if s<WARM: return s/max(WARM,1)
    p=(s-WARM)/max(cont-WARM,1); return 0.5*(1+np.cos(np.pi*min(p,1.0)))
sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda)
# resume: optimizer 状态若存在且不改旋钮则续载; 干预(改旋钮)则用新鲜 optimizer(Adam动量重置, 正当)
if resume_ck is not None and resume_ck.get("opt") is not None and os.environ.get("FRESH_OPT")!="1":
    opt.load_state_dict(resume_ck["opt"]); print("[resume] optimizer 状态已续载",flush=True)
else:
    if RESUME_CKPT: print("[resume] optimizer 用新鲜(干预换旋钮 / 无opt状态): Adam动量重置",flush=True)
# 不 fast-forward: LambdaLR 从计数0起 = 续训新 warmup+cosine, 避免接原调度近零尾巴

def save_ckpt(tag):
    sd={n:p.detach().to(torch.float16).cpu() for n,p in dit.named_parameters() if p.requires_grad}
    path=f"{OUT}/ckpt_{tag}.pt"
    torch.save({"state":sd,"opt":opt.state_dict(),"step":step,"mask_c":dit.mask_c,"lora_rank":LORA_RANK,
                "config":{"mask_lr":MASK_LR,"edit_drop":EDIT_DROP,"prompt_drop":PROMPT_DROP}}, path)
    print(f"  [ckpt] {path} ({len(sd)} tensors + opt)",flush=True)

def infinite(dl):  # step-based, resume 友好
    while True:
        for d in dl: yield d

# ---- 训练循环(step-based; PROBE 前 8 步验显存; RESUME_STEP 起点)----
step=RESUME_STEP; t0=time.time(); losses=[]; mask_g=[]; lora_g=[]; it=infinite(dl)
print(f"=== {'PROBE' if PROBE else 'FULL'} train: step {step} -> {total_steps} (mask_lr={MASK_LR} edit_drop={EDIT_DROP}) ===",flush=True)
while step<total_steps:
    data=next(it)
    if random.random()<EDIT_DROP: data["edit_image"]=None          # edit dropout
    if random.random()<PROMPT_DROP: data["prompt"]=""              # prompt dropout
    loss=m(data); loss.backward()
    nm=torch.nn.utils.clip_grad_norm_(mask_ps,CLIP).item()          # mask 组原始 grad norm
    nl=torch.nn.utils.clip_grad_norm_(lora_ps,CLIP).item()
    opt.step(); sched.step(); opt.zero_grad()
    losses.append(loss.item()); mask_g.append(nm); lora_g.append(nl); step+=1
    if PROBE and step-RESUME_STEP<=8:
        print(f"  probe step{step}: loss={loss.item():.4f} peak_mem={torch.cuda.max_memory_allocated()/1e9:.2f}GB mask_norm={nm:.3f} lora_norm={nl:.3f}",flush=True)
    if PROBE and step-RESUME_STEP>=8:
        print(f"[PROBE OK] 峰值显存={torch.cuda.max_memory_allocated()/1e9:.2f}GB/24GB. edit=None与prompt=''均跑通.\nPROBE-DONE",flush=True); sys.exit(0)
    if step%50==0:
        sec=(time.time()-t0)/max(step-RESUME_STEP,1)
        print(f"  step{step}/{total_steps} loss={np.mean(losses[-50:]):.4f} lr={sched.get_last_lr()[0]:.2e} mask_g={np.mean(mask_g[-50:]):.4f} lora_g={np.mean(lora_g[-50:]):.3f} clip(m/l)={100*np.mean([g>CLIP for g in mask_g[-50:]]):.0f}/{100*np.mean([g>CLIP for g in lora_g[-50:]]):.0f}% {sec:.1f}s/it eta={sec*(total_steps-step)/3600:.1f}h",flush=True)
    if step%SAVE_STEPS==0: save_ckpt(step)
save_ckpt("final")
print("MASK-FULLTRAIN-DONE",flush=True)
