#!/usr/bin/env python3
"""续训仪表盘(代理链: 真实pre + 采样mask -> 生成 -> ChangeOS逐类服从性 + FID-lite)。
固定 112 瓦片(data_store/dashboard_tiles.csv, 3事件×~40, OOD同数据集, 按事件写对灾种prompt)。
每 checkpoint 跑一次, 逐事件分开记数, 追加到 dashboard_trend.csv。停机: 逐类服从性连续两点±0.02内=平台。
GPU 活(生成+ChangeOS+FID都要GPU), 与训练不能并发 -> 事后对存档 ckpt 跑。
用法: flux2_dashboard.py <ckpt.pt> <step_tag>"""
import sys, os, csv, json, subprocess, shutil
sys.path.insert(0,"/media/csudxy504/zl/DiffSynth-Studio/examples/flux2/model_training")
sys.path.insert(0,"/media/csudxy504/zl/xbd_pipeline_v4/scripts")
import numpy as np, torch
from PIL import Image
from scipy.ndimage import label
from train import Flux2ImageTrainingModule
ROOT="/media/csudxy504/zl/xbd_pipeline_v4"
CKPT=sys.argv[1]; STEP=sys.argv[2]
TILES=f"{ROOT}/data_store/dashboard_tiles.csv"
WORK=f"{ROOT}/outputs/dashboard/step_{STEP}"; os.makedirs(WORK,exist_ok=True)
TREND=f"{ROOT}/data_store/dashboard_trend.csv"
CHANGEOS_PY="/media/csudxy504/zl/conda_envs/inpainting/bin/python"
CHANGEOS_CFG=f"{ROOT}/configs/stage3/changeos_paper_strict_r50_1024.py"
CHANGEOS_CKPT=f"{ROOT}/weights/changeos/changeos_r50_official_statedict.pth"
PROBS=[0.1,0.3,0.3,0.3]

def sample_instance_mask(footprint, seed):  # 逐建筑实例抽等级(整栋一色), 固定seed保跨测点可比
    rng=np.random.default_rng(seed); lab,n=label(footprint); mk=np.zeros(footprint.shape,np.uint8)
    for inst in range(1,n+1): mk[lab==inst]=rng.choice([1,2,3,4],p=PROBS)
    return mk

rows=list(csv.DictReader(open(TILES)))
events=sorted(set(r["event"] for r in rows))
print(f"[dash] step={STEP} ckpt={os.path.basename(CKPT)} | {len(rows)}瓦片 {len(events)}事件",flush=True)

# ---- 载入(bf16) + 按名载入 ckpt ----
B="/media/csudxy504/zl/DiffSynth-Studio/models/black-forest-labs"
TE=[f"{B}/FLUX.2-klein-4B/text_encoder/model-0000{i}-of-00002.safetensors" for i in (1,2)]
m=Flux2ImageTrainingModule(model_paths=json.dumps([TE,f"{B}/FLUX.2-klein-base-4B/transformer/diffusion_pytorch_model.safetensors",f"{B}/FLUX.2-klein-4B/vae/diffusion_pytorch_model.safetensors"]),
    tokenizer_path=f"{B}/FLUX.2-klein-4B/tokenizer", trainable_models=None, lora_base_model="dit",
    lora_target_modules=open("/tmp/flux2_tgt.txt").read().strip(), lora_rank=64,
    use_gradient_checkpointing=False, extra_inputs="edit_image,mask", fp8_models=None, task="sft", device="cuda")
dit=m.pipe.dit
sd=torch.load(CKPT,map_location="cpu",weights_only=False)["state"]; named=dict(dit.named_parameters()); ld=0  # 续训ckpt含opt(numpy), 需False
with torch.no_grad():
    for k,v in sd.items():
        if k in named: named[k].copy_(v.to(named[k].dtype).to(named[k].device)); ld+=1
assert ld==len(sd), f"载入不全 {ld}/{len(sd)}"; m.eval()
print(f"[dash] 载入 {ld}/{len(sd)} tensors",flush=True)

# ---- 逐事件: 生成(采样mask, 按事件prompt) -> xView2目录(gen/real 分开供FID)----
def onehot(mk): return torch.nn.functional.one_hot(torch.from_numpy(mk).long(),5).permute(2,0,1).float().unsqueeze(0)
for ev in events:
    g=f"{WORK}/{ev}"; os.makedirs(f"{g}/images",exist_ok=True); os.makedirs(f"{g}/targets",exist_ok=True)
    os.makedirs(f"{g}/_genpost",exist_ok=True); os.makedirs(f"{g}/_realpost",exist_ok=True)  # FID 用
    er=[r for r in rows if r["event"]==ev]
    for i,r in enumerate(er):
        pre=Image.open(r["pre"]).convert("RGB").resize((512,512))
        lab=np.array(Image.open(r["mask"]).resize((512,512),Image.NEAREST))
        mk=sample_instance_mask(lab>0, seed=hash(r["stem"])%(2**31))  # 固定seed
        oh=onehot(mk).to(m.pipe.device,m.pipe.torch_dtype)
        img=m.pipe(prompt=r["prompt"], edit_image=[pre], mask=oh, height=512,width=512,num_inference_steps=28,cfg_scale=4,seed=0)
        st=r["stem"]
        img.resize((1024,1024)).save(f"{g}/images/{st}_post_disaster.png")
        shutil.copy(r["pre"], f"{g}/images/{st}_pre_disaster.png")
        Image.fromarray(mk).resize((1024,1024),Image.NEAREST).save(f"{g}/targets/{st}_post_disaster_target.png")
        pt=r["mask"].replace("_post_disaster_target","_pre_disaster_target")
        if os.path.exists(pt): shutil.copy(pt, f"{g}/targets/{st}_pre_disaster_target.png")
        img.resize((299,299)).save(f"{g}/_genpost/{st}.png")           # FID: 生成post
        Image.open(r["post"]).convert("RGB").resize((299,299)).save(f"{g}/_realpost/{st}.png")  # FID: 真实post
    print(f"[dash] {ev}: 生成 {len(er)} 张",flush=True)

# ---- 逐事件: ChangeOS服从性 + FID-lite ----
def changeos(gendir):
    ej=f"{gendir}/scores.json"
    subprocess.run([CHANGEOS_PY,f"{ROOT}/scripts/evaluate_changeos_object_based.py","--config_path",CHANGEOS_CFG,
        "--ckpt",CHANGEOS_CKPT,"--dataset_dir",gendir,"--inference_mode","object","--device","cuda","--output_json",ej],
        capture_output=True,text=True)
    return json.load(open(ej)) if os.path.exists(ej) else None
def fid_lite(g):
    r=subprocess.run(["/media/csudxy504/zl/conda_envs/zimage/bin/python","-m","pytorch_fid",f"{g}/_genpost",f"{g}/_realpost","--device","cuda"],capture_output=True,text=True)
    import re; mm=re.search(r"FID:\s*([0-9.]+)",r.stdout+r.stderr); return float(mm.group(1)) if mm else float("nan")

new=[]
for ev in events:
    g=f"{WORK}/{ev}"; sc=changeos(g); fid=fid_lite(g)
    if sc is None: print(f"[dash] {ev}: ChangeOS eval 失败"); continue
    row={"step":STEP,"event":ev,"dam_f1":round(sc["dam_f1"],4),"loc_f1":round(sc["loc_f1"],4),
         "minor":round(sc["f1_minor"],4),"major":round(sc["f1_major"],4),"destroyed":round(sc["f1_destroyed"],4),
         "fid_lite":round(fid,2),"n":len([r for r in rows if r["event"]==ev])}
    new.append(row)
    print(f"[dash] {ev}: dam_f1={row['dam_f1']} minor={row['minor']} major={row['major']} destroyed={row['destroyed']} loc={row['loc_f1']} FID-lite={row['fid_lite']}",flush=True)

# ---- 追加趋势 csv ----
fields=["step","event","dam_f1","loc_f1","minor","major","destroyed","fid_lite","n"]
exists=os.path.exists(TREND)
with open(TREND,"a",newline="") as f:
    w=csv.DictWriter(f,fieldnames=fields)
    if not exists: w.writeheader()
    w.writerows(new)
print(f"[dash] 追加 {len(new)} 行 -> {TREND}",flush=True)
print("DASH-DONE",flush=True)
