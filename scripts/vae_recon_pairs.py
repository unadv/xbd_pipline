#!/usr/bin/env python3
"""VAE 重建含损毁瓦片的 pre+post(给 ChangeOS 一致性测试用)。"""
import glob, random, torch, numpy as np
from pathlib import Path
from PIL import Image
from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig
ROOT=Path("/media/csudxy504/zl/xbd_pipeline_v4")
SRC=ROOT/"data_store/stage3/xview2_E1_real_only/train"
OUT=ROOT/"outputs/vae_recon_pairs"; OUT.mkdir(parents=True,exist_ok=True)
pipe=Flux2ImagePipeline.from_pretrained(torch_dtype=torch.bfloat16,device="cuda",model_configs=[
    ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B",origin_file_pattern="vae/diffusion_pytorch_model.safetensors")])
print("vae loaded",flush=True)
def recon(im):
    x=torch.from_numpy(np.asarray(im.resize((512,512)))).permute(2,0,1)[None].float()/127.5-1
    with torch.no_grad(): r=pipe.vae.decode(pipe.vae.encode(x.to("cuda",torch.bfloat16)))
    return Image.fromarray(((r[0].float().permute(1,2,0).clamp(-1,1).cpu().numpy()+1)*127.5).astype(np.uint8))
posts=sorted(glob.glob(str(SRC/"targets/*_post_disaster_target.png"))); random.Random(5).shuffle(posts)
n=0; stems=[]
for tp in posts:
    stem=Path(tp).name.replace("_post_disaster_target.png","")
    lab=np.asarray(Image.open(tp).convert("L"))
    if not ((lab>=2)&(lab<=4)).any(): continue
    pre=SRC/"images"/f"{stem}_pre_disaster.png"; post=SRC/"images"/f"{stem}_post_disaster.png"
    if not(pre.exists() and post.exists()): continue
    recon(Image.open(pre).convert("RGB")).save(OUT/f"{stem}_pre.png")
    recon(Image.open(post).convert("RGB")).save(OUT/f"{stem}_post.png")
    stems.append(stem); n+=1
    if (n)%20==0: print(f"  {n}/50",flush=True)
    if n>=50: break
(OUT/"stems.txt").write_text("\n".join(stems))
print(f"DONE {n} 对重建 -> {OUT}",flush=True)
