#!/usr/bin/env python3
"""mask-conditioned 合成数据生成(mask 的第三条调用路径: 训练/定位之后的推理)。
按名载入全量 ckpt 的 mask 模块+LoRA(同 signoff), 按 NeDS [0.1,0.3,0.3,0.3] 逐建筑实例采样等级,
走已接通的推理 mask 参数。smoke 模式先生成一张+打印损毁区注入 norm(防推理侧静默丢 mask)。
用法: flux2_mask_gen.py <ckpt.pt> smoke [tile_stem]   |   ... batch <target_meta.csv> <n>
关键: 采样单元=建筑实例(整栋一色, scipy.label 连通域), 不是逐像素(逐像素=椒盐 mask=OOD=崩)。"""
import sys, os, json
sys.path.insert(0,"/media/csudxy504/zl/DiffSynth-Studio/examples/flux2/model_training")
sys.path.insert(0,"/media/csudxy504/zl/xbd_pipeline_v4/scripts")
import numpy as np, torch
from PIL import Image
from scipy.ndimage import label
from train import Flux2ImageTrainingModule
ROOT="/media/csudxy504/zl/xbd_pipeline_v4"
CKPT=sys.argv[1]; MODE=sys.argv[2] if len(sys.argv)>2 else "smoke"
PROBS=[0.1,0.3,0.3,0.3]  # NeDS 推荐, P(minor/major/destroyed 里的 level1-4)
E1=f"{ROOT}/data_store/stage3/xview2_E1_real_only/train"

def sample_instance_mask(footprint, probs=PROBS, seed=0):
    """footprint: (H,W) bool 建筑区; 逐连通域(建筑实例)抽 1 个等级, 整栋一色 -> 0-4 mask"""
    rng=np.random.default_rng(seed)
    lab,n=label(footprint)
    mk=np.zeros(footprint.shape,np.uint8)
    for inst in range(1,n+1):
        mk[lab==inst]=rng.choice([1,2,3,4],p=probs)
    return mk,n

def onehot(mk):
    return torch.nn.functional.one_hot(torch.from_numpy(mk).long(),5).permute(2,0,1).float().unsqueeze(0)

# ---- 加载 + 按名载入 ckpt ----
B="/media/csudxy504/zl/DiffSynth-Studio/models/black-forest-labs"
TE=[f"{B}/FLUX.2-klein-4B/text_encoder/model-0000{i}-of-00002.safetensors" for i in (1,2)]
m=Flux2ImageTrainingModule(model_paths=json.dumps([TE,f"{B}/FLUX.2-klein-base-4B/transformer/diffusion_pytorch_model.safetensors",f"{B}/FLUX.2-klein-4B/vae/diffusion_pytorch_model.safetensors"]),
    tokenizer_path=f"{B}/FLUX.2-klein-4B/tokenizer", trainable_models=None, lora_base_model="dit",
    lora_target_modules=open("/tmp/flux2_tgt.txt").read().strip(), lora_rank=64,
    use_gradient_checkpointing=False, extra_inputs="edit_image,mask", fp8_models=None, task="sft", device="cuda")
dit=m.pipe.dit
sd=torch.load(CKPT,map_location="cpu",weights_only=False)["state"]; named=dict(dit.named_parameters()); loaded=0
with torch.no_grad():
    for n_,v in sd.items():
        if n_ in named: named[n_].copy_(v.to(named[n_].dtype).to(named[n_].device)); loaded+=1
assert loaded==len(sd), f"按名载入不全 {loaded}/{len(sd)}"
print(f"[载入] {CKPT} -> {loaded}/{len(sd)} tensors",flush=True); m.eval()

def gen_one(pre_img, mk, prompt, seed=0, dbg=False):
    oh=onehot(mk).to(m.pipe.device,m.pipe.torch_dtype)
    if dbg: dit._dbg=True
    img=m.pipe(prompt=prompt, edit_image=[pre_img], mask=oh, height=512,width=512,num_inference_steps=28,cfg_scale=4,seed=seed)
    norm=None
    if dbg:
        dit._dbg=False
        inj=dit._dbg_inj.float(); bb=dit._dbg_bb.float(); mkt=dit._dbg_mask.float()
        dmg=(mkt[:,2:].sum(1)>0); B_,H,W=dmg.shape
        dtok=dmg.reshape(B_,H//16,16,W//16,16).any(4).any(2).reshape(B_,-1)
        inn=inj.norm(dim=-1); bbn=bb.norm(dim=-1); sel=dtok[:,:inn.shape[1]]
        norm=(inn[sel].mean()/bbn[sel].mean()).item() if sel.any() else float("nan")
    return img,norm

if MODE=="smoke":
    stem=sys.argv[3] if len(sys.argv)>3 else "moore-tornado_00000051"
    pre=Image.open(f"{E1}/images/{stem}_pre_disaster.png").convert("RGB").resize((512,512))
    tgt=np.array(Image.open(f"{E1}/targets/{stem}_post_disaster_target.png").resize((512,512),Image.NEAREST))
    foot=(tgt>0)  # 建筑区(重采样等级, 不用原等级)
    mk,n=sample_instance_mask(foot,seed=0)
    ev=stem.rsplit("_",2)[0].replace("-"," ")
    prompt=f"aerial satellite image after a {ev.split()[-1] if 'fire' in ev or 'flood' in ev else 'disaster'}"
    print(f"[smoke] tile={stem} 建筑实例数={n} 采样等级分布={np.bincount(mk[mk>0],minlength=5)[1:]}",flush=True)
    OUT=f"{ROOT}/outputs/flux2_mask_gen_smoke"; os.makedirs(OUT,exist_ok=True)
    img,norm=gen_one(pre,mk,prompt,dbg=True)
    img.save(f"{OUT}/smoke_gen.png"); pre.save(f"{OUT}/smoke_pre.png")
    Image.fromarray((mk*60).astype(np.uint8)).save(f"{OUT}/smoke_mask.png")
    print(f"[smoke] 损毁区注入 norm = {norm:.4f}  ({'✓ 非静默丢(~0.4量级)' if norm and norm>0.15 else '⚠ 疑静默丢/太弱'})",flush=True)
    print(f"[smoke] saved {OUT}/smoke_{{gen,pre,mask}}.png",flush=True)
    print("SMOKE-DONE",flush=True)
else:  # batch: 对目标域 synth_neds(pre + 采样target)逐瓦片生成, 存 xView2 格式(target=输入mask, 供服从性评估)
    import glob, shutil
    SRC=sys.argv[3]; OUTDIR=sys.argv[4]; LIM=int(sys.argv[5]) if len(sys.argv)>5 else 10**9
    PROMPT=sys.argv[6] if len(sys.argv)>6 else "aerial satellite image after a disaster"
    RESAMPLE=os.environ.get("RESAMPLE")=="1"  # 默认复用 NeDS 同批 mask(公平); =1 则实例级重采样
    GEN_SEED=int(os.environ.get("GEN_SEED",0))  # 扩散采样 seed(多seed跑方差用)
    os.makedirs(f"{OUTDIR}/images",exist_ok=True); os.makedirs(f"{OUTDIR}/targets",exist_ok=True)
    pres=sorted(glob.glob(f"{SRC}/images/*_pre_disaster.png"))[:LIM]
    print(f"[batch] {len(pres)} 瓦片 SRC={SRC} resample={RESAMPLE} prompt='{PROMPT}'",flush=True)
    for i,pp in enumerate(pres):
        stem=os.path.basename(pp).replace("_pre_disaster.png","")
        mp=f"{SRC}/targets/{stem}_post_disaster_target.png"
        if not os.path.exists(mp): continue
        pre=Image.open(pp).convert("RGB").resize((512,512))
        lab=np.array(Image.open(mp).resize((512,512),Image.NEAREST))
        if RESAMPLE:  # 实例级重采样 [0.1,0.3,0.3,0.3](整栋一色)
            mk,_=sample_instance_mask(lab>0,seed=i)
        else:
            mk=lab.astype(np.uint8)  # 复用 NeDS 同批 mask
        img,_=gen_one(pre,mk,PROMPT,seed=GEN_SEED,dbg=False)
        img.resize((1024,1024)).save(f"{OUTDIR}/images/{stem}_post_disaster.png")
        shutil.copy(pp,f"{OUTDIR}/images/{stem}_pre_disaster.png")
        # target = 生成时用的 mask(供服从性 = ChangeOS读出 vs 此mask); 存原分辨率
        Image.fromarray(mk).resize((1024,1024),Image.NEAREST).save(f"{OUTDIR}/targets/{stem}_post_disaster_target.png")
        # pre 的 localization target(xView2 需要), 复制原 pre_target 若有
        pt=f"{SRC}/targets/{stem}_pre_disaster_target.png"
        if os.path.exists(pt): shutil.copy(pt,f"{OUTDIR}/targets/{stem}_pre_disaster_target.png")
        if (i+1)%20==0: print(f"  [batch] {i+1}/{len(pres)}",flush=True)
    print(f"[batch] done -> {OUTDIR} (xView2格式, target=输入mask)",flush=True)
    print("BATCH-DONE",flush=True)
