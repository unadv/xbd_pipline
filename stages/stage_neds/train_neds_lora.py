#!/usr/bin/env python3
"""few-shot 生成式适配:在冻结的 NeDS 上 LoRA 微调(v-prediction 重建真实 post)。

路 B 地基。训练 loop 完全对齐 neds_diffusers.py 的前向:
  pre_latents = vae.encode(pre)*scaling  → controlnet 的 pre_latents
  post_mask   = 5通道onehot(真实损毁label) → controlnet 的 controlnet_cond
  目标        = vae.encode(真实post)*scaling 加噪后的 v-prediction
只更新 LoRA(unet/controlnet 注意力),base 全冻结。

用法:
  自检(过拟合单瓦片,验证 loop 正确):
    python train_neds_lora.py --event santa-rosa-wildfire --selfcheck
  正式适配(k-shot):
    python train_neds_lora.py --event santa-rosa-wildfire --k 10 --seed 0 --steps 800
"""
import argparse, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
sys.path.insert(0, str(ROOT/"stages/stage_neds/_official"))
from diffusers import DiffusionPipeline
from neds_diffusers import NeDS
from peft import LoraConfig, inject_adapter_in_model

RES = 512

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", default="santa-rosa-wildfire")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--event-label", type=int, default=2)   # 与生成时一致(火灾猜测)
    ap.add_argument("--prompt", default="A satellite image after a natural disaster.")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lora-target", choices=["unet","controlnet","both"], default="both")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--selfcheck", action="store_true", help="过拟合单瓦片验证 loop")
    return ap.parse_args()

def load_img(p, mode="RGB"):
    return Image.open(p).convert(mode).resize((RES,RES), Image.BICUBIC if mode=="RGB" else Image.NEAREST)

def to_tensor_pm1(img):  # RGB -> [-1,1] [1,3,H,W]
    a = np.asarray(img).astype(np.float32)/255.0
    return (torch.from_numpy(a).permute(2,0,1).unsqueeze(0)*2-1)

def mask_5ch(label_img):  # 损毁label(0..4) -> [1,5,H,W] onehot
    lab = np.asarray(label_img)
    if lab.max() > 4:
        lab = np.rint(lab.astype(np.float32)/255.0*4.0).astype(np.int64)
    lab = np.clip(lab,0,4).astype(np.int64)
    oh = np.eye(5,dtype=np.float32)[lab].transpose(2,0,1)
    return torch.from_numpy(oh).unsqueeze(0)

def collect_tiles(event, k, seed, selfcheck):
    d = ROOT/f"data_store/stage3/fewshot/{event}/k{k}_s{seed}"
    if selfcheck or not d.exists():
        # 自检:从源池随便取一张有建筑的瓦片
        src = ROOT/"data_store/stage3/xview2_E1_real_only/train"
        for p in sorted((src/"targets").glob(f"{event}_*_post_disaster_target.png")):
            stem = p.name.replace("_post_disaster_target.png","")
            return [(src/"images"/f"{stem}_pre_disaster.png",
                     src/"images"/f"{stem}_post_disaster.png",
                     src/"targets"/f"{stem}_post_disaster_target.png")][:1]
    tiles=[]
    for p in sorted((d/"targets").glob("*_post_disaster_target.png")):
        stem = p.name.replace("_post_disaster_target.png","")
        tiles.append((d/"images"/f"{stem}_pre_disaster.png",
                      d/"images"/f"{stem}_post_disaster.png",
                      d/"targets"/f"{stem}_post_disaster_target.png"))
    return tiles

def main():
    args = parse_args()
    dev = "cuda"; dt = torch.float32   # 自检用 fp32 保正确,后续可切 bf16
    cn = NeDS.from_pretrained(str(ROOT/"weights/neds/nds_v1_tier3_512_diffusers_bf16"), torch_dtype=dt)
    pipe = DiffusionPipeline.from_pretrained(
        str(ROOT/"weights/base/stable-diffusion-2-1"),
        custom_pipeline=str(ROOT/"stages/stage_neds/_official/neds_diffusers.py"),
        controlnet=cn, torch_dtype=dt, safety_checker=None, requires_safety_checker=False).to(dev)
    vae, unet, controlnet, sched = pipe.vae, pipe.unet, pipe.controlnet, pipe.scheduler
    print(f"prediction_type={sched.config.prediction_type}  vae_scaling={vae.config.scaling_factor}")
    assert sched.config.prediction_type == "v_prediction"

    for m in (vae, unet, controlnet): m.requires_grad_(False)
    lcfg = LoraConfig(r=args.rank, lora_alpha=args.rank,
                      target_modules=["to_q","to_k","to_v","to_out.0"], init_lora_weights="gaussian")
    if args.lora_target in ("unet","both"):       inject_adapter_in_model(lcfg, unet)
    if args.lora_target in ("controlnet","both"): inject_adapter_in_model(lcfg, controlnet)
    unet.enable_gradient_checkpointing()
    try: controlnet.enable_gradient_checkpointing()
    except Exception: pass
    params = [p for p in list(unet.parameters())+list(controlnet.parameters()) if p.requires_grad]
    print(f"可训练 LoRA 参数: {sum(p.numel() for p in params)/1e6:.2f}M")

    # 文本条件(固定 prompt,无 CFG),编码一次
    with torch.no_grad():
        prompt_embeds, _ = pipe.encode_prompt(args.prompt, dev, 1, False, None)

    tiles = collect_tiles(args.event, args.k, args.seed, args.selfcheck)
    print(f"训练瓦片数: {len(tiles)}  (event={args.event})")
    # 预编码(数据极少,直接全load)
    data=[]
    for pre_p, post_p, lab_p in tiles:
        pre = to_tensor_pm1(load_img(pre_p)).to(dev,dt)
        post = to_tensor_pm1(load_img(post_p)).to(dev,dt)
        m = mask_5ch(load_img(lab_p,"L")).to(dev,dt)
        with torch.no_grad():
            pre_lat = vae.encode(pre).latent_dist.sample()*vae.config.scaling_factor
            post_lat = vae.encode(post).latent_dist.sample()*vae.config.scaling_factor
        data.append((pre_lat, post_lat, m))

    opt = torch.optim.AdamW(params, lr=args.lr)
    ev = torch.tensor([args.event_label], device=dev, dtype=torch.int64)
    unet.train(); controlnet.train()
    for step in range(args.steps):
        if args.event_label < 0:   # 随机灾种(0-5),对齐 NeDS 原文做法
            ev = torch.randint(0, 6, (1,), device=dev, dtype=torch.int64)
        pre_lat, post_lat, m = data[step % len(data)]
        noise = torch.randn_like(post_lat)
        t = torch.randint(0, sched.config.num_train_timesteps, (1,), device=dev).long()
        noisy = sched.add_noise(post_lat, noise, t)
        down, mid = controlnet(noisy, t, encoder_hidden_states=prompt_embeds,
                               pre_latents=pre_lat, event_labels=ev, controlnet_cond=m,
                               conditioning_scale=1.0, return_dict=False)
        pred = unet(noisy, t, encoder_hidden_states=prompt_embeds,
                    down_block_additional_residuals=down,
                    mid_block_additional_residual=mid, return_dict=False)[0]
        target = sched.get_velocity(post_lat, noise, t)
        loss = F.mse_loss(pred.float(), target.float())
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0 or step == args.steps-1:
            print(f"  step {step:4d}  loss {loss.item():.4f}", flush=True)

    out = Path(args.out) if args.out else ROOT/f"output/neds_lora/{args.event}_k{args.k}_s{args.seed}_{args.lora_target}_r{args.rank}"
    out.mkdir(parents=True, exist_ok=True)
    def save_lora(model, path):
        sd = {n: p.detach().cpu() for n,p in model.named_parameters() if "lora_" in n}
        torch.save(sd, path); return len(sd)
    if args.lora_target in ("unet","both"):       print("unet lora tensors:", save_lora(unet, out/"unet_lora.pt"))
    if args.lora_target in ("controlnet","both"): print("controlnet lora tensors:", save_lora(controlnet, out/"controlnet_lora.pt"))
    print(f"LoRA 已存 -> {out}")

    if args.selfcheck:
        # 过拟合后生成,看是否复现该瓦片(loop 正确性的金标准)
        unet.eval(); controlnet.eval()
        pre_p, post_p, lab_p = tiles[0]
        pre = to_tensor_pm1(load_img(pre_p)).to(dev,dt)
        m = mask_5ch(load_img(lab_p,"L")).to(dev,dt)
        with torch.no_grad():
            img = pipe(prompt=args.prompt, negative_prompt="", pre_image=pre, post_mask=m,
                       event_label=ev, num_inference_steps=30, guidance_scale=7.5,
                       generator=torch.Generator(dev).manual_seed(0), height=RES, width=RES).images[0]
        canvas = Image.new("RGB",(RES*3,RES),"white")
        canvas.paste(load_img(pre_p),(0,0)); canvas.paste(load_img(post_p),(RES,0)); canvas.paste(img,(RES*2,0))
        canvas.save(out/"selfcheck_pre_realpost_gen.png")
        print(f"自检图(pre|真实post|过拟合生成)-> {out/'selfcheck_pre_realpost_gen.png'}")
        print("若第3格≈第2格 → 训练 loop 正确(已能把生成拉向目标)")

if __name__ == "__main__":
    main()
