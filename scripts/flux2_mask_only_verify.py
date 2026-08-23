#!/usr/bin/env python3
"""⑤' mask-only 消融验收(把命题问干净):训练去掉 edit_image,mask+通用prompt→post,
mask 成唯一空间信息源。判读表(先立后看):
- 替换评估: 抽mask比值≥1.3=确证 | <1.1=学不动(疑注入强度 C_mask/proj 弱, 其次步数)
- 非对称定位: 落指定象限=过 | 转置=rearrange错排 | 弥散=mask-only下不可容忍,通路问题
- grad启动: proj前~50步内爬=edit抢活(全量上edit dropout) | ~250+步才动=欠训练/迟滞
防假阳性: 所有样本同一通用prompt(prompt不携带样本区分信息)+ mask图案彼此差异大。"""
import sys, glob, os, json
sys.path.insert(0,"/media/csudxy504/zl/DiffSynth-Studio/examples/flux2/model_training")
sys.path.insert(0,"/media/csudxy504/zl/xbd_pipeline_v4/scripts")
import numpy as np, torch
from PIL import Image
from train import Flux2ImageTrainingModule
from flux2_mask_operator import MaskCropResizeOneHot
ROOT="/media/csudxy504/zl/xbd_pipeline_v4"; SRC=f"{ROOT}/data_store/stage3/xview2_E1_real_only/train"
OUT=f"{ROOT}/outputs/flux2_mask_only"; os.makedirs(OUT,exist_ok=True)
GENERIC_PROMPT="post-disaster satellite image"  # 统一,不携带样本区分信息

# ---- 戏剧性损毁 + 事件多样(mask 图案差异大)瓦片 ----
cand=[]
for tp in sorted(glob.glob(f"{SRC}/targets/*_post_disaster_target.png")):
    st=tp.split("/")[-1].replace("_post_disaster_target.png","")
    if not os.path.exists(f"{SRC}/images/{st}_post_disaster.png"): continue
    a=np.array(Image.open(tp)); dmg=float((a>=2).mean())
    if dmg>0.08 and all((a==c).any() for c in (2,3,4)): cand.append((st,dmg))
# 按事件去重,取损毁最多的,凑 6 张
seen={}; tiles=[]
for st,dmg in sorted(cand,key=lambda x:-x[1]):
    ev=st.rsplit("_",2)[0]
    if seen.get(ev,0)<1:
        seen[ev]=1; tiles.append(st)
    if len(tiles)>=6: break
if len(tiles)<3: tiles=[st for st,_ in sorted(cand,key=lambda x:-x[1])[:6]]  # 兜底
print("mask-only 瓦片:",tiles,flush=True); assert len(tiles)>=2

# ---- 加载(本地) + ④解冻; extra_inputs 只 mask(去 edit)----
B="/media/csudxy504/zl/DiffSynth-Studio/models/black-forest-labs"
TE=[f"{B}/FLUX.2-klein-4B/text_encoder/model-0000{i}-of-00002.safetensors" for i in (1,2)]
m=Flux2ImageTrainingModule(model_paths=json.dumps([TE,f"{B}/FLUX.2-klein-base-4B/transformer/diffusion_pytorch_model.safetensors",f"{B}/FLUX.2-klein-4B/vae/diffusion_pytorch_model.safetensors"]),
    tokenizer_path=f"{B}/FLUX.2-klein-4B/tokenizer", trainable_models=None, lora_base_model="dit",
    lora_target_modules=open("/tmp/flux2_tgt.txt").read().strip(), lora_rank=64,
    use_gradient_checkpointing=True, extra_inputs="mask", fp8_models="dit", task="sft", device="cuda")
dit=m.pipe.dit
for mod in (dit.mask_encoder, dit.mask_proj):
    for p in mod.parameters(): p.requires_grad=True
params=[p for p in m.parameters() if p.requires_grad]
op=MaskCropResizeOneHot(base_path="",num_classes=5,height=512,width=512,height_division_factor=16,width_division_factor=16,expect_input_size=(1024,1024))
def mkdata(st):
    return {"image":Image.open(f"{SRC}/images/{st}_post_disaster.png").convert("RGB").resize((512,512)),
            "prompt":GENERIC_PROMPT, "mask":op(f"{SRC}/targets/{st}_post_disaster_target.png")}  # 无 edit_image
datas=[mkdata(st) for st in tiles]

# ---- overfit(随机t, mask-only)----
opt=torch.optim.AdamW(params, lr=1e-4); STEPS=700
losses=[]; gp_curve=[]; ge_curve=[]; gp0=None; engage_step=None
print("=== mask-only overfit ===",flush=True)
for step in range(STEPS):
    loss=m(datas[step%len(datas)]); loss.backward()
    gp=dit.mask_proj.weight.grad.norm().item() if dit.mask_proj.weight.grad is not None else 0
    ge=sum((p.grad.norm()**2 for p in dit.mask_encoder.parameters() if p.grad is not None))**0.5
    torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); opt.zero_grad()
    losses.append(loss.item()); gp_curve.append(gp); ge_curve.append(float(ge))
    if gp0 is None: gp0=gp
    if engage_step is None and gp>3*gp0 and step>3: engage_step=step  # proj 明确爬升的步
    if step%50==0 or step==STEPS-1: print(f"  step{step}: loss={loss.item():.4f} gp={gp:.2e} ge={ge:.2e}",flush=True)
print(f"\n[grad启动] mask_proj 明确爬升 @ step {engage_step} → " + ("edit抢活假设(<50)" if (engage_step or 999)<50 else "欠训练/迟滞(>250)" if (engage_step or 0)>250 else "中间区"),flush=True)

# ---- 替换评估(固定 t-grid 5点, 真/零 mask; mask-only 无 edit)----
m.eval(); d=datas[0]
inp=m.transfer_data_to_device(m.get_pipeline_inputs(d), m.pipe.device, m.pipe.torch_dtype)
for unit in m.pipe.units: inp=m.pipe.unit_runner(unit, m.pipe, *inp)
shared,posi,_=inp; S={**shared,**posi}; sch=m.pipe.scheduler
models={n:getattr(m.pipe,n) for n in m.pipe.in_iteration_models}
il=S["input_latents"]; torch.manual_seed(0); noise=torch.randn_like(il)
tgrid=[int(x) for x in np.linspace(50,950,5)]
def eloss(mask_v):
    ls=[]
    for ti in tgrid:
        t=sch.timesteps[ti].unsqueeze(0).to(il.dtype).to(il.device)
        lat=sch.add_noise(il,noise,t); tgt=sch.training_target(il,noise,t)
        S2={**S,"latents":lat,"mask":mask_v,"timestep":t}
        with torch.no_grad(): pred=m.pipe.model_fn(**models,**{k:v for k,v in S2.items() if k not in models})
        ls.append(torch.nn.functional.mse_loss(pred.float(),tgt.float()).item())
    return float(np.mean(ls))
L_real=eloss(S["mask"]); L_zero=eloss(torch.zeros_like(S["mask"])); ratio=L_zero/L_real
print(f"\n[替换评估] loss(真mask)={L_real:.4f} loss(零mask)={L_zero:.4f} 比值={ratio:.3f}")
print("  判读:", "✓ 确证(≥1.3)" if ratio>=1.3 else ("⚠ 学不动(<1.1)→疑注入强度/步数" if ratio<1.1 else "△ 中间(1.1-1.3)"),flush=True)

# ---- 曲线 ----
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,3,figsize=(15,4))
ax[0].plot(losses); ax[0].set_title("mask-only overfit loss"); ax[0].grid(alpha=.3)
ax[1].plot(gp_curve,color="#c0392b"); ax[1].axvline(engage_step or 0,ls="--",color="gray")
ax[1].set_title(f"mask_proj grad (engage@{engage_step})"); ax[1].grid(alpha=.3)
ax[2].plot(ge_curve,color="#2980b9"); ax[2].set_title("mask_encoder grad"); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/curves.png",dpi=120); print(f"saved {OUT}/curves.png")

# ---- 非对称定位(mask-only 模型 + 已接通的推理 mask)----
print("\n=== 非对称定位(左上象限 destroyed)===",flush=True)
asym=np.zeros((512,512),np.uint8); asym[:200,:200]=4
oh=torch.nn.functional.one_hot(torch.from_numpy(asym).long(),5).permute(2,0,1).float().unsqueeze(0).to(m.pipe.device,m.pipe.torch_dtype)
try:
    img=m.pipe(prompt=GENERIC_PROMPT, mask=oh, height=512,width=512,num_inference_steps=28,cfg_scale=3,seed=0)
    img.save(f"{OUT}/asym_gen.png"); Image.fromarray(asym*60).save(f"{OUT}/asym_mask.png")
    print(f"saved {OUT}/asym_gen.png (对照 asym_mask.png: 损毁应在左上象限; 转置=错排; 弥散=通路问题)")
except Exception as e:
    print("非对称生成失败:",str(e)[:150])
print("MASK-ONLY-DONE",flush=True)
