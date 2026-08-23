#!/usr/bin/env python3
"""round-4: 延长收割(非新实验)。只动 round-3 的两个量: lr x10->x20, steps 700->2000。
- mask 通路 lr=2e-3(x20; x30 会把 proj 末段单步波动 3.6e-2 推到 clip 边缘, 污染 lr 变量, 故止于 x20)
- 每100步在固定 t-grid 测替换比值 -> 比值曲线(天花板终审: 持续爬=纯欠训 / S型平在1.2x=天花板)
- 先存 checkpoint 再绘图/出图; matplotlib 标签全 ASCII(round-3 栽在 CJK 字体挂起)
- asym 生成挪到 savefig 之前(防绘图挂起连累出图)
天花板判据(四者同现才坐实): 注入>=0.4 + proj饱和 + fx平台 + 比值<1.3。"""
import sys, glob, os, json
sys.path.insert(0,"/media/csudxy504/zl/DiffSynth-Studio/examples/flux2/model_training")
sys.path.insert(0,"/media/csudxy504/zl/xbd_pipeline_v4/scripts")
import numpy as np, torch
from PIL import Image
from train import Flux2ImageTrainingModule
from flux2_mask_operator import MaskCropResizeOneHot
ROOT="/media/csudxy504/zl/xbd_pipeline_v4"; SRC=f"{ROOT}/data_store/stage3/xview2_E1_real_only/train"
OUT=f"{ROOT}/outputs/flux2_mask_only_v4"; os.makedirs(OUT,exist_ok=True)
GENERIC_PROMPT="post-disaster satellite image"; MASK_LR=2e-3; BASE_LR=1e-4; STEPS=2000

# ---- 同选法瓦片(四轮可比)----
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
print("mask-only v4 tiles:",tiles,flush=True); assert len(tiles)>=2

# ---- 加载 + 解冻 ----
B="/media/csudxy504/zl/DiffSynth-Studio/models/black-forest-labs"
TE=[f"{B}/FLUX.2-klein-4B/text_encoder/model-0000{i}-of-00002.safetensors" for i in (1,2)]
m=Flux2ImageTrainingModule(model_paths=json.dumps([TE,f"{B}/FLUX.2-klein-base-4B/transformer/diffusion_pytorch_model.safetensors",f"{B}/FLUX.2-klein-4B/vae/diffusion_pytorch_model.safetensors"]),
    tokenizer_path=f"{B}/FLUX.2-klein-4B/tokenizer", trainable_models=None, lora_base_model="dit",
    lora_target_modules=open("/tmp/flux2_tgt.txt").read().strip(), lora_rank=64,
    use_gradient_checkpointing=True, extra_inputs="mask", fp8_models="dit", task="sft", device="cuda")
dit=m.pipe.dit
for mod in (dit.mask_encoder, dit.mask_proj):
    for p in mod.parameters(): p.requires_grad=True
MP=("mask_encoder","mask_proj")
mask_ps=[p for n,p in dit.named_parameters() if p.requires_grad and n.startswith(MP)]
mask_ids={id(p) for p in mask_ps}
lora_ps=[p for p in m.parameters() if p.requires_grad and id(p) not in mask_ids]
print(f"C_mask={dit.mask_c} mask_lr={MASK_LR} base_lr={BASE_LR} steps={STEPS}",flush=True)
op=MaskCropResizeOneHot(base_path="",num_classes=5,height=512,width=512,height_division_factor=16,width_division_factor=16,expect_input_size=(1024,1024))
def mkdata(st):
    return {"image":Image.open(f"{SRC}/images/{st}_post_disaster.png").convert("RGB").resize((512,512)),
            "prompt":GENERIC_PROMPT, "mask":op(f"{SRC}/targets/{st}_post_disaster_target.png")}
datas=[mkdata(st) for st in tiles]

# ---- 固定 t-grid 参考 ----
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
zero_mask=torch.zeros_like(S_ref["mask"])

# ---- overfit + 比值曲线(每100步)+ 分组 clip ----
opt=torch.optim.AdamW([{"params":mask_ps,"lr":MASK_LR},{"params":lora_ps,"lr":BASE_LR}])
tr_loss=[]; fx_loss=[]; fx_step=[]; ratio_c=[]; gp_c=[]; gm_c=[]; gb_c=[]; clipm=[]; engage=None; g0=None
print("=== v4 overfit (2000 steps) ===",flush=True)
for step in range(STEPS):
    if step%100==0:
        was=dit.training; dit.eval()
        Lr=fixed_eval(S_ref["mask"]); Lz=fixed_eval(zero_mask); ra=Lz/max(Lr,1e-9)
        fx_loss.append(Lr); fx_step.append(step); ratio_c.append(ra)
        if was: dit.train()
        print(f"  [eval] step{step}: fx={Lr:.4f} ratio={ra:.3f}",flush=True)
    loss=m(datas[step%len(datas)]); loss.backward()
    gp=dit.mask_proj.weight.grad.norm().item() if dit.mask_proj.weight.grad is not None else 0
    nm=torch.nn.utils.clip_grad_norm_(mask_ps,1.0).item()
    nb=torch.nn.utils.clip_grad_norm_(lora_ps,1.0).item()
    opt.step(); opt.zero_grad()
    tr_loss.append(loss.item()); gp_c.append(gp); gm_c.append(nm); gb_c.append(nb); clipm.append(1 if nm>1.0 else 0)
    if g0 is None: g0=gp
    if engage is None and gp>3*g0 and step>3: engage=step
    if step%200==0 or step==STEPS-1: print(f"  step{step}: loss={loss.item():.4f} proj_g={gp:.2e} mask_norm={nm:.3f}{'(clip)' if nm>1 else ''} lora_norm={nb:.3f}",flush=True)
clip_rate=100*np.mean(clipm)
print(f"\n[grad] engage@{engage} clip_rate={clip_rate:.0f}% proj_g first/mid/last={np.mean(gp_c[:100]):.2e}/{np.mean(gp_c[900:1100]):.2e}/{np.mean(gp_c[-100:]):.2e}",flush=True)

# ---- 存 checkpoint(先于绘图/出图; 过1.3后非对称图直接从此出, 不再重训)----
ckpt={n:p.detach().to(torch.float16).cpu() for n,p in dit.named_parameters() if p.requires_grad}
torch.save({"state":ckpt,"tiles":tiles,"mask_c":dit.mask_c,"mask_lr":MASK_LR,"steps":STEPS}, f"{OUT}/ckpt.pt")
print(f"[ckpt] saved {OUT}/ckpt.pt ({len(ckpt)} tensors)",flush=True)

# ---- B 冒烟诊断 ----
dit.eval(); dit._dbg=True; _=fixed_eval(S_ref["mask"]); dit._dbg=False
inj=dit._dbg_inj.float(); bb=dit._dbg_bb.float(); mk=dit._dbg_mask.float()
dmg_px=(mk[:,2:].sum(1)>0); B_,H,W=dmg_px.shape
dmg_tok=dmg_px.reshape(B_,H//16,16,W//16,16).any(4).any(2).reshape(B_,-1)
inj_n=inj.norm(dim=-1); bb_n=bb.norm(dim=-1); sel=dmg_tok[:,:inj_n.shape[1]]
r_dmg=(inj_n[sel].mean()/bb_n[sel].mean()).item() if sel.any() else float("nan")
r_all=(inj_n.mean()/bb_n.mean()).item()
print(f"\n[diag] dmg-token inj/backbone = {r_dmg:.4f} (all {r_all:.4f}) [r1~0.04 r3~0.48 target0.3-0.5]",flush=True)

# ---- C 替换评估(终值)----
L_real=fixed_eval(S_ref["mask"]); L_zero=fixed_eval(zero_mask); ratio=L_zero/L_real
ratio_c.append(ratio); fx_step.append(STEPS)
print(f"[subst] loss(real)={L_real:.4f} loss(zero)={L_zero:.4f} ratio={ratio:.3f}")
print("  verdict:", "PASS(>=1.3)" if ratio>=1.3 else ("BROKEN(<1.1)" if ratio<1.1 else "MID(1.1-1.3)"),flush=True)
# 天花板终审(需人读曲线形状): proj 是否饱和 + fx 是否平台
proj_sat = np.mean(gp_c[-100:]) <= 1.2*np.mean(gp_c[900:1100])
fx_plateau = abs(fx_loss[-1]-fx_loss[-3])<0.01 if len(fx_loss)>=3 else False
print(f"[ceiling-check] proj_saturated={proj_sat} fx_plateau={fx_plateau} inj={r_dmg:.2f} ratio={ratio:.3f} -> "
      + ("CEILING confirmed (go multi-point)" if (proj_sat and fx_plateau and r_dmg>=0.4 and ratio<1.3) else "still under-training or PASS"),flush=True)

# ---- 非对称定位(在 savefig 之前, 防绘图挂起连累)----
print("\n=== asym localization (top-left destroyed) ===",flush=True)
asym=np.zeros((512,512),np.uint8); asym[:200,:200]=4
oh=torch.nn.functional.one_hot(torch.from_numpy(asym).long(),5).permute(2,0,1).float().unsqueeze(0).to(m.pipe.device,m.pipe.torch_dtype)
try:
    img=m.pipe(prompt=GENERIC_PROMPT, mask=oh, height=512,width=512,num_inference_steps=28,cfg_scale=3,seed=0)
    img.save(f"{OUT}/asym_gen.png"); Image.fromarray(asym*60).save(f"{OUT}/asym_mask.png")
    print(f"saved {OUT}/asym_gen.png",flush=True)
except Exception as e:
    print("asym gen failed:",str(e)[:150],flush=True)

# ---- 曲线(ASCII 标签 only)----
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,4,figsize=(20,4))
ax[0].plot(tr_loss,alpha=.3,label="train(rand t)"); ax[0].plot(fx_step[:len(fx_loss)],fx_loss,"o-",color="k",label="fixed t-grid")
ax[0].set_title("loss convergence"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(fx_step,ratio_c,"o-",color="#c0392b"); ax[1].axhline(1.3,ls="--",color="g"); ax[1].axhline(1.0,ls=":",color="gray")
ax[1].set_title("SUBST RATIO curve (final witness)"); ax[1].set_xlabel("step"); ax[1].grid(alpha=.3)
ax[2].plot(gp_c,color="#8e44ad"); ax[2].axvline(engage or 0,ls="--",color="gray"); ax[2].set_title(f"proj grad (saturated? engage@{engage})"); ax[2].grid(alpha=.3)
ax[3].axis("off"); ax[3].text(.05,.5,f"inj/backbone(dmg)={r_dmg:.3f}\nfinal ratio={ratio:.3f}\nproj_sat={proj_sat}\nfx_plateau={fx_plateau}\nclip_rate={clip_rate:.0f}%",fontsize=13,va="center")
plt.tight_layout(); plt.savefig(f"{OUT}/curves.png",dpi=120); print(f"saved {OUT}/curves.png",flush=True)
print("MASK-ONLY-V4-DONE",flush=True)
