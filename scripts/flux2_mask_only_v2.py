#!/usr/bin/env python3
"""round-2: mask-only 复测(只动 gain + C_mask 两个变量)。
架构改: mask_proj 正常初始化 + mask_gain 标量零初始化, 注入=gain*proj(feat); C_mask 32->128。
产出(对同一判据: 比值≥1.3 + 非对称落象限):
  A 固定 t-grid 每50步 loss 曲线 -> 判"乱跳"是采样噪声还是真不收敛
  B 冒烟诊断(训后ckpt): 损毁区token 的 ‖注入‖/‖主干‖ norm 比 + proj梯度/主干梯度 比
  C 替换评估(真/零mask 比值) + 非对称定位"""
import sys, glob, os, json
sys.path.insert(0,"/media/csudxy504/zl/DiffSynth-Studio/examples/flux2/model_training")
sys.path.insert(0,"/media/csudxy504/zl/xbd_pipeline_v4/scripts")
import numpy as np, torch
from PIL import Image
from train import Flux2ImageTrainingModule
from flux2_mask_operator import MaskCropResizeOneHot
ROOT="/media/csudxy504/zl/xbd_pipeline_v4"; SRC=f"{ROOT}/data_store/stage3/xview2_E1_real_only/train"
OUT=f"{ROOT}/outputs/flux2_mask_only_v2"; os.makedirs(OUT,exist_ok=True)
GENERIC_PROMPT="post-disaster satellite image"

# ---- 戏剧性损毁 + 事件多样瓦片(与 round-1 同选法, 保证两轮可比)----
cand=[]
for tp in sorted(glob.glob(f"{SRC}/targets/*_post_disaster_target.png")):
    st=tp.split("/")[-1].replace("_post_disaster_target.png","")
    if not os.path.exists(f"{SRC}/images/{st}_post_disaster.png"): continue
    a=np.array(Image.open(tp)); dmg=float((a>=2).mean())
    if dmg>0.08 and all((a==c).any() for c in (2,3,4)): cand.append((st,dmg))
seen={}; tiles=[]
for st,dmg in sorted(cand,key=lambda x:-x[1]):
    ev=st.rsplit("_",2)[0]
    if seen.get(ev,0)<1: seen[ev]=1; tiles.append(st)
    if len(tiles)>=6: break
print("mask-only v2 瓦片:",tiles,flush=True); assert len(tiles)>=2

# ---- 加载 + ④解冻(extra_inputs 只 mask)----
B="/media/csudxy504/zl/DiffSynth-Studio/models/black-forest-labs"
TE=[f"{B}/FLUX.2-klein-4B/text_encoder/model-0000{i}-of-00002.safetensors" for i in (1,2)]
m=Flux2ImageTrainingModule(model_paths=json.dumps([TE,f"{B}/FLUX.2-klein-base-4B/transformer/diffusion_pytorch_model.safetensors",f"{B}/FLUX.2-klein-4B/vae/diffusion_pytorch_model.safetensors"]),
    tokenizer_path=f"{B}/FLUX.2-klein-4B/tokenizer", trainable_models=None, lora_base_model="dit",
    lora_target_modules=open("/tmp/flux2_tgt.txt").read().strip(), lora_rank=64,
    use_gradient_checkpointing=True, extra_inputs="mask", fp8_models="dit", task="sft", device="cuda")
dit=m.pipe.dit
for mod in (dit.mask_encoder, dit.mask_proj):
    for p in mod.parameters(): p.requires_grad=True
dit.mask_gain.requires_grad=True
print(f"C_mask={dit.mask_c}  mask_gain初值={dit.mask_gain.item():.3f} (应为0)",flush=True)
mask_names=("mask_encoder","mask_proj","mask_gain")
lora_ps=[p for n,p in dit.named_parameters() if p.requires_grad and not n.startswith(mask_names)]
params=[p for p in m.parameters() if p.requires_grad]
op=MaskCropResizeOneHot(base_path="",num_classes=5,height=512,width=512,height_division_factor=16,width_division_factor=16,expect_input_size=(1024,1024))
def mkdata(st):
    return {"image":Image.open(f"{SRC}/images/{st}_post_disaster.png").convert("RGB").resize((512,512)),
            "prompt":GENERIC_PROMPT, "mask":op(f"{SRC}/targets/{st}_post_disaster_target.png")}
datas=[mkdata(st) for st in tiles]

# ---- 预算固定 t-grid 参考(每50步复用, 隔离采样噪声)----
def build_S(d):
    inp=m.transfer_data_to_device(m.get_pipeline_inputs(d), m.pipe.device, m.pipe.torch_dtype)
    for unit in m.pipe.units: inp=m.pipe.unit_runner(unit, m.pipe, *inp)
    s,p,_=inp; return {**s,**p}
S_ref=build_S(datas[0]); sch=m.pipe.scheduler
models={n:getattr(m.pipe,n) for n in m.pipe.in_iteration_models}
il_ref=S_ref["input_latents"]; torch.manual_seed(0); noise_ref=torch.randn_like(il_ref)
tgrid=[int(x) for x in np.linspace(50,950,5)]
def fixed_eval(mask_v):
    ls=[]
    for ti in tgrid:
        t=sch.timesteps[ti].unsqueeze(0).to(il_ref.dtype).to(il_ref.device)
        lat=sch.add_noise(il_ref,noise_ref,t); tgt=sch.training_target(il_ref,noise_ref,t)
        S2={**S_ref,"latents":lat,"mask":mask_v,"timestep":t}
        with torch.no_grad(): pred=m.pipe.model_fn(**models,**{k:v for k,v in S2.items() if k not in models})
        ls.append(torch.nn.functional.mse_loss(pred.float(),tgt.float()).item())
    return float(np.mean(ls))

# ---- overfit(随机t)+ 每步记 proj/主干梯度 + 每50步固定t-grid loss ----
opt=torch.optim.AdamW(params, lr=1e-4); STEPS=700
tr_loss=[]; fx_loss=[]; fx_step=[]; gp_c=[]; gb_c=[]; gain_c=[]; engage=None; g0=None
print("=== mask-only v2 overfit ===",flush=True)
for step in range(STEPS):
    was=dit.training
    if step%50==0:
        dit.eval(); fx=fixed_eval(S_ref["mask"]); fx_loss.append(fx); fx_step.append(step)
        if was: dit.train()
    loss=m(datas[step%len(datas)]); loss.backward()
    gp=dit.mask_proj.weight.grad.norm().item() if dit.mask_proj.weight.grad is not None else 0
    gb=sum((p.grad.norm()**2 for p in lora_ps if p.grad is not None))**0.5
    torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); opt.zero_grad()
    tr_loss.append(loss.item()); gp_c.append(gp); gb_c.append(float(gb)); gain_c.append(dit.mask_gain.item())
    if g0 is None: g0=gp
    if engage is None and gp>3*g0 and step>3: engage=step
    if step%50==0 or step==STEPS-1: print(f"  step{step}: loss={loss.item():.4f} fx={fx_loss[-1]:.4f} gp={gp:.2e} gb={float(gb):.2e} gain={dit.mask_gain.item():.4f}",flush=True)
print(f"\n[grad启动] proj 明确爬升 @ step {engage}; gain 终值={dit.mask_gain.item():.4f}",flush=True)

# ---- B 冒烟诊断(训后ckpt, 损毁区token)----
dit.eval(); dit._dbg=True
_=fixed_eval(S_ref["mask"])  # 触发一次带 stash 的前向(用 tgrid 里第一个 t)
dit._dbg=False
inj=dit._dbg_inj.float(); bb=dit._dbg_bb.float(); mk=dit._dbg_mask.float()  # (B,HW,inner),(B,HW,inner),(B,5,512,512)
# 损毁区 token: level>=2 的像素下采样到 32x32 token 网格(row-major)
dmg_px=(mk[:,2:].sum(1)>0)  # (B,512,512)
B_,H,W=dmg_px.shape; th=H//16; tw=W//16
dmg_tok=dmg_px.reshape(B_,th,16,tw,16).any(4).any(2).reshape(B_,-1)  # (B, th*tw)
inj_n=inj.norm(dim=-1); bb_n=bb.norm(dim=-1)  # (B,HW)
sel=dmg_tok[:, :inj_n.shape[1]]
if sel.any():
    r_dmg=(inj_n[sel].mean()/bb_n[sel].mean()).item()
else:
    r_dmg=float("nan")
r_all=(inj_n.mean()/bb_n.mean()).item()
gp_last=np.mean(gp_c[-20:]); gb_last=np.mean(gb_c[-20:])
print(f"\n[冒烟诊断] 损毁区token ‖注入‖/‖主干‖ = {r_dmg:.4f}  (全token {r_all:.4f})")
print(f"[冒烟诊断] proj梯度/主干梯度(末20步均) = {gp_last/max(gb_last,1e-12):.4f}  (proj={gp_last:.2e} 主干={gb_last:.2e})",flush=True)

# ---- C 替换评估 ----
L_real=fixed_eval(S_ref["mask"]); L_zero=fixed_eval(torch.zeros_like(S_ref["mask"])); ratio=L_zero/L_real
print(f"\n[替换评估] loss(真mask)={L_real:.4f} loss(零mask)={L_zero:.4f} 比值={ratio:.3f}")
print("  判读:", "✓ 确证(≥1.3)" if ratio>=1.3 else ("⚠ 学不动(<1.1)" if ratio<1.1 else "△ 中间(1.1-1.3)"),flush=True)

# ---- 曲线 ----
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,4,figsize=(20,4))
ax[0].plot(tr_loss,alpha=.4,label="train(随机t)"); ax[0].plot(fx_step,fx_loss,"o-",color="k",label="fixed t-grid")
ax[0].set_title("loss: 乱跳=采样噪声? 看黑线是否降"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(gp_c,color="#c0392b",label="proj"); ax[1].plot(gb_c,color="#7f8c8d",alpha=.6,label="主干LoRA")
ax[1].axvline(engage or 0,ls="--",color="gray"); ax[1].set_title(f"grad (engage@{engage})"); ax[1].legend(); ax[1].grid(alpha=.3)
ax[2].plot(gain_c,color="#27ae60"); ax[2].set_title(f"mask_gain 爬升(终{gain_c[-1]:.3f})"); ax[2].grid(alpha=.3)
ax[3].axis("off"); ax[3].text(.05,.5,f"损毁区注入/主干={r_dmg:.3f}\n全token={r_all:.3f}\nproj/主干梯度={gp_last/max(gb_last,1e-12):.3f}\n替换比值={ratio:.3f}\ngain终值={gain_c[-1]:.3f}",fontsize=13,va="center")
plt.tight_layout(); plt.savefig(f"{OUT}/curves.png",dpi=120); print(f"saved {OUT}/curves.png")

# ---- 非对称定位 ----
print("\n=== 非对称定位(左上象限 destroyed)===",flush=True)
asym=np.zeros((512,512),np.uint8); asym[:200,:200]=4
oh=torch.nn.functional.one_hot(torch.from_numpy(asym).long(),5).permute(2,0,1).float().unsqueeze(0).to(m.pipe.device,m.pipe.torch_dtype)
try:
    img=m.pipe(prompt=GENERIC_PROMPT, mask=oh, height=512,width=512,num_inference_steps=28,cfg_scale=3,seed=0)
    img.save(f"{OUT}/asym_gen.png"); Image.fromarray(asym*60).save(f"{OUT}/asym_mask.png")
    print(f"saved {OUT}/asym_gen.png (损毁应在左上象限)")
except Exception as e:
    print("非对称生成失败:",str(e)[:150])
print("MASK-ONLY-V2-DONE",flush=True)
