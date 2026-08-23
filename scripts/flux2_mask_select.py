#!/usr/bin/env python3
"""checkpoint 选型三件套(消费 batch 生成的 xView2 目录):
  (a) 服从性 = ChangeOS 官方权重读生成图, object-based F1_dam vs 输入采样mask(逐类) —— 最贴下游, 主判据
  (b) 布局护栏 = 同一 eval 的 F1_loc(场景崩塌则定位掉) —— 不崩即可, 非越高越好
  (c) minor 抽查 = 把 minor(2) 建筑的 pre|gen crop 存出供人眼看(全链路最脆的类)
选型: 选 (a) 最高 且 (b) 不崩 的 checkpoint, 不是 loss 最低的。
用法: flux2_mask_select.py <gen_xview2_dir> <tag>   (gen_dir 由 flux2_mask_gen.py batch 产出)"""
import sys, os, subprocess, re, json, glob
import numpy as np
from PIL import Image
from scipy.ndimage import label
ROOT="/media/csudxy504/zl/xbd_pipeline_v4"
GEN=sys.argv[1]; TAG=sys.argv[2] if len(sys.argv)>2 else "sel"
CHANGEOS_CFG=f"{ROOT}/configs/stage3/changeos_paper_strict_r50_1024.py"
CHANGEOS_CKPT=f"{ROOT}/weights/changeos/changeos_r50_official_statedict.pth"
OUT=f"{ROOT}/outputs/flux2_mask_select/{TAG}"; os.makedirs(OUT,exist_ok=True)

# ---- (a)+(b): 复用官方 object-based 评估(--output_json 稳解析; target=输入mask -> dam_f1即服从性) ----
print(f"[select] (a)(b) ChangeOS 官方 object-based eval on {GEN} ...",flush=True)
ej=f"{OUT}/changeos_scores.json"
CHANGEOS_PY="/media/csudxy504/zl/conda_envs/inpainting/bin/python"  # ever+torchange 在此 env, 非 zimage
cmd=[CHANGEOS_PY, f"{ROOT}/scripts/evaluate_changeos_object_based.py",
     "--config_path",CHANGEOS_CFG,"--ckpt",CHANGEOS_CKPT,"--dataset_dir",GEN,
     "--inference_mode","object","--device","cuda","--output_json",ej]
res=subprocess.run(cmd,capture_output=True,text=True)
open(f"{OUT}/changeos_eval.log","w").write(res.stdout+res.stderr)
assert os.path.exists(ej), f"eval 未产出 JSON, 见 {OUT}/changeos_eval.log 尾部:\n"+ (res.stdout+res.stderr)[-800:]
sc=json.load(open(ej))  # 键: loc_f1 dam_f1 final_f1 f1_no_damage f1_minor f1_major f1_destroyed
metrics={"F1_dam_overall":sc["dam_f1"],"F1_loc":sc["loc_f1"],"F1_final":sc["final_f1"],
         "F1_minor":sc["f1_minor"],"F1_major":sc["f1_major"],"F1_destroyed":sc["f1_destroyed"]}
print(f"[select] (a) 服从性 dam_f1={metrics['F1_dam_overall']:.4f} | minor/major/destroyed={metrics['F1_minor']:.3f}/{metrics['F1_major']:.3f}/{metrics['F1_destroyed']:.3f}",flush=True)
print(f"[select] (b) 布局护栏 loc_f1={metrics['F1_loc']:.4f} (场景崩塌则骤降)",flush=True)

# ---- (c): minor 建筑 crop 抽查(pre|gen 并排)----
mc=f"{OUT}/minor_crops"; os.makedirs(mc,exist_ok=True); saved=0
for tp in sorted(glob.glob(f"{GEN}/targets/*_post_disaster_target.png")):
    if saved>=24: break
    stem=os.path.basename(tp).replace("_post_disaster_target.png","")
    gp=f"{GEN}/images/{stem}_post_disaster.png"; pp=f"{GEN}/images/{stem}_pre_disaster.png"
    if not (os.path.exists(gp) and os.path.exists(pp)): continue
    lab=np.array(Image.open(tp)); pre=np.array(Image.open(pp).resize(lab.shape[::-1])); gen=np.array(Image.open(gp).resize(lab.shape[::-1]))
    inst,n=label(lab==2)  # minor 实例
    for r in range(1,n+1):
        ys,xs=np.where(inst==r)
        if len(ys)<80: continue  # 太小跳过
        y0,y1,x0,x1=ys.min(),ys.max(),xs.min(),xs.max()
        pad=8; y0,x0=max(0,y0-pad),max(0,x0-pad); y1,x1=min(lab.shape[0],y1+pad),min(lab.shape[1],x1+pad)
        crop=np.concatenate([pre[y0:y1,x0:x1],gen[y0:y1,x0:x1]],axis=1)  # 左pre 右gen
        Image.fromarray(crop).save(f"{mc}/{stem}_minor{r}.png"); saved+=1
        if saved>=24: break
print(f"[select] (c) minor crop 抽查 {saved} 张 -> {mc}(左pre 右gen)",flush=True)

# ---- 选型行 ----
row={"tag":TAG,"gen_dir":GEN,**metrics,"minor_crops":saved}
open(f"{OUT}/select_row.json","w").write(json.dumps(row,ensure_ascii=False,indent=2))
print(f"\n[选型行] {TAG}: F1_dam(服从性)={metrics['F1_dam_overall']:.4f} F1_loc(护栏)={metrics['F1_loc']:.4f} minor抽查={saved}张",flush=True)
print(f"  判据: 选 F1_dam 最高 且 F1_loc 不崩(相对基线不骤降)的 ckpt。行已存 {OUT}/select_row.json",flush=True)
print("SELECT-DONE",flush=True)
