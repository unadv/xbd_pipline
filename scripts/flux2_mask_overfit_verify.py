#!/usr/bin/env python3
"""⑤ overfit 四步验收:
1) 4瓦片小集合 overfit(随机t,dropout off)到收敛,log loss + mask_proj/encoder grad norm;
2) 收敛后固定 t-grid(5点)替换评估:真/零 mask、真/零 edit 的 loss;
3) 非对称 mask(仅左上象限 destroyed)生成,看空间定位;
4) grad norm 曲线存图。"""
import sys, glob, os, json
sys.path.insert(0,"/media/csudxy504/zl/DiffSynth-Studio/examples/flux2/model_training")
sys.path.insert(0,"/media/csudxy504/zl/xbd_pipeline_v4/scripts")
import numpy as np, torch
from PIL import Image
from train import Flux2ImageTrainingModule
from flux2_mask_operator import MaskCropResizeOneHot
ROOT="/media/csudxy504/zl/xbd_pipeline_v4"; SRC=f"{ROOT}/data_store/stage3/xview2_E1_real_only/train"
OUT=f"{ROOT}/outputs/flux2_mask_overfit"; os.makedirs(OUT,exist_ok=True)

# ---- 挑 4 张损毁密集瓦片(2,3,4 都有)----
tiles=[]
for tp in sorted(glob.glob(f"{SRC}/targets/*_post_disaster_target.png")):
    st=tp.split("/")[-1].replace("_post_disaster_target.png","")
    if not (os.path.exists(f"{SRC}/images/{st}_pre_disaster.png") and os.path.exists(f"{SRC}/images/{st}_post_disaster.png")): continue
    a=np.array(Image.open(tp))
    if all((a==c).any() for c in (2,3,4)) and (a>=2).mean()>0.03:
        tiles.append(st)
    if len(tiles)>=4: break
print("overfit 瓦片:",tiles,flush=True); assert len(tiles)>=2

# ---- 加载(本地路径,无下载)+ ④解冻 ----
B="/media/csudxy504/zl/DiffSynth-Studio/models/black-forest-labs"
TE=[f"{B}/FLUX.2-klein-4B/text_encoder/model-0000{i}-of-00002.safetensors" for i in (1,2)]
m=Flux2ImageTrainingModule(model_paths=json.dumps([TE,f"{B}/FLUX.2-klein-base-4B/transformer/diffusion_pytorch_model.safetensors",f"{B}/FLUX.2-klein-4B/vae/diffusion_pytorch_model.safetensors"]),
    tokenizer_path=f"{B}/FLUX.2-klein-4B/tokenizer", trainable_models=None, lora_base_model="dit",
    lora_target_modules=open("/tmp/flux2_tgt.txt").read().strip(), lora_rank=64,
    use_gradient_checkpointing=True, extra_inputs="edit_image,mask", fp8_models="dit", task="sft", device="cuda")
dit=m.pipe.dit
for mod in (dit.mask_encoder, dit.mask_proj):
    for p in mod.parameters(): p.requires_grad=True
params=[p for p in m.parameters() if p.requires_grad]
print(f"可训参数张量: {len(params)} (LoRA + mask模块)",flush=True)
op=MaskCropResizeOneHot(base_path="",num_classes=5,height=512,width=512,height_division_factor=16,width_division_factor=16,expect_input_size=(1024,1024))
def mkdata(st,prompt="aerial satellite image after a disaster"):
    return {"image":Image.open(f"{SRC}/images/{st}_post_disaster.png").convert("RGB").resize((512,512)),
            "prompt":prompt,"edit_image":Image.open(f"{SRC}/images/{st}_pre_disaster.png").convert("RGB").resize((512,512)),
            "mask":op(f"{SRC}/targets/{st}_post_disaster_target.png")}
datas=[mkdata(st) for st in tiles]

# ---- 1) overfit(随机t)----
opt=torch.optim.AdamW(params, lr=1e-4)
STEPS=400; losses=[]; gp_curve=[]; ge_curve=[]
print("=== overfit 开始 ===",flush=True)
for step in range(STEPS):
    data=datas[step%len(datas)]
    loss=m(data); loss.backward()
    gp=dit.mask_proj.weight.grad.norm().item() if dit.mask_proj.weight.grad is not None else 0
    ge=sum((p.grad.norm()**2 for p in dit.mask_encoder.parameters() if p.grad is not None))**0.5
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); opt.zero_grad()
    losses.append(loss.item()); gp_curve.append(gp); ge_curve.append(float(ge))
    if step%40==0 or step==STEPS-1: print(f"  step{step}: loss={loss.item():.4f} gp={gp:.2e} ge={ge:.2e}",flush=True)

# ---- 2) 替换评估(固定 t-grid 5点,真/零 mask, 真/零 edit)----
print("\n=== 替换评估(固定t,取5点均值)===",flush=True)
m.eval()
d=datas[0]
inp = m.get_pipeline_inputs(d)
inp = m.transfer_data_to_device(inp, m.pipe.device, m.pipe.torch_dtype)
for unit in m.pipe.units: inp = m.pipe.unit_runner(unit, m.pipe, *inp)
shared, posi, _ = inp
S = {**shared, **posi}
sch = m.pipe.scheduler
models = {n: getattr(m.pipe, n) for n in m.pipe.in_iteration_models}
il = S["input_latents"]; torch.manual_seed(0); noise = torch.randn_like(il)
tgrid = [int(x) for x in np.linspace(50, 950, 5)]
def eval_loss(mask_v, edit_v):
    ls=[]
    for ti in tgrid:
        t = sch.timesteps[ti].unsqueeze(0).to(il.dtype).to(il.device)
        lat = sch.add_noise(il, noise, t); tgt = sch.training_target(il, noise, t)
        S2 = {**S, "latents": lat, "mask": mask_v, "timestep": t}
        if edit_v is not None: S2["edit_latents"] = edit_v
        with torch.no_grad(): pred = m.pipe.model_fn(**models, **{k:v for k,v in S2.items() if k not in models})
        ls.append(torch.nn.functional.mse_loss(pred.float(), tgt.float()).item())
    return float(np.mean(ls))
real_mask = S["mask"]; zero_mask = torch.zeros_like(real_mask)
real_edit = S.get("edit_latents"); zero_edit = torch.zeros_like(real_edit) if real_edit is not None else None
L_real = eval_loss(real_mask, real_edit)
L_zeromask = eval_loss(zero_mask, real_edit)
L_zeroedit = eval_loss(real_mask, zero_edit)
print(f"loss(真mask,真edit) = {L_real:.4f}")
print(f"loss(零mask,真edit) = {L_zeromask:.4f}  → 比值 {L_zeromask/L_real:.3f} (>1 说明mask有用; <1.5 需结合edit看)")
print(f"loss(真mask,零edit) = {L_zeroedit:.4f}  → 比值 {L_zeroedit/L_real:.3f} (edit通路是否被用)")

# ---- 4) grad norm + loss 曲线 ----
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,3,figsize=(15,4))
ax[0].plot(losses); ax[0].set_title("overfit loss"); ax[0].set_xlabel("step"); ax[0].grid(alpha=.3)
ax[1].plot(gp_curve,color="#c0392b"); ax[1].set_title("mask_proj grad norm (零起步→爬升→回落?)"); ax[1].grid(alpha=.3)
ax[2].plot(ge_curve,color="#2980b9"); ax[2].set_title("mask_encoder grad norm (滞后启动?)"); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/curves.png",dpi=120); print(f"\nsaved {OUT}/curves.png")

# ---- 3) 非对称 mask 生成(仅左上象限 destroyed)----
print("\n=== 非对称 mask 生成(左上象限 destroyed)===",flush=True)
asym=np.zeros((512,512),np.uint8); asym[:200,:200]=4   # 左上一块 destroyed
oh=torch.nn.functional.one_hot(torch.from_numpy(asym).long(),5).permute(2,0,1).float().unsqueeze(0)
pre=datas[0]["edit_image"]
try:
    img=m.pipe(prompt="aerial satellite image after a disaster", edit_image=[pre], mask=oh.to(m.pipe.device,m.pipe.torch_dtype),
               height=512,width=512,num_inference_steps=28,cfg_scale=3,seed=0)
    img.save(f"{OUT}/asym_gen.png"); Image.fromarray(asym*60).save(f"{OUT}/asym_mask.png")
    print(f"saved {OUT}/asym_gen.png (对照 asym_mask.png: 损毁应在左上象限)")
except Exception as e:
    print("生成失败(pipe不支持mask推理参数?):",str(e)[:120])
print("TURKEY-OVERFIT-DONE",flush=True)
