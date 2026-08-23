import numpy as np, glob, random, csv, os, time
from pathlib import Path
from PIL import Image
ROOT=Path("/media/csudxy504/zl/xbd_pipeline_v4")
TGT=ROOT/"data_store/stage3/normalized_targets/tier3/targets"
OUT=ROOT/"data_store/flux2_tier3"; (OUT/"images").mkdir(parents=True,exist_ok=True)
IMGDIRS=["data_store/stage3/xview2_E1_real_only/train/images",
         "data_store/stage3/xview2_E3_real_plus_synth/train/images"]
EVMAP={"portugal-wildfire":("wildfire","Portugal"),"pinery-bushfire":("bushfire","South Australia"),
 "woolsey-fire":("wildfire","California, USA"),"nepal-flooding":("flood","Nepal"),
 "tuscaloosa-tornado":("tornado","Tuscaloosa, USA"),"lower-puna-volcano":("volcanic eruption","Hawaii, USA"),
 "moore-tornado":("tornado","Moore, USA"),"joplin-tornado":("tornado","Joplin, USA"),
 "sunda-tsunami":("tsunami","Sunda Strait, Indonesia")}
COL={0:(0,0,0),1:(60,180,75),2:(255,225,25),3:(245,130,48),4:(230,25,75)}
# 一次性建索引 stem->path
t0=time.time(); IDX={}
for d in IMGDIRS:
    for p in glob.glob(f"{ROOT}/{d}/*_disaster.png"):
        IDX[Path(p).name]=p
print(f"索引 {len(IDX)} 图, {time.time()-t0:.1f}s",flush=True)
posts=sorted(glob.glob(f"{TGT}/*_post_disaster_target.png")); random.Random(7).shuffle(posts)
rows=[]; N=4000
for pth in posts:
    stem=Path(pth).name.replace("_post_disaster_target.png","")
    ev=next((e for e in EVMAP if stem.startswith(e)),None)
    if not ev: continue
    pre=IDX.get(f"{stem}_pre_disaster.png"); post=IDX.get(f"{stem}_post_disaster.png")
    if not(pre and post): continue
    lab=np.asarray(Image.open(pth).convert("L").resize((1024,1024),Image.NEAREST))
    if not (lab>=1).any(): continue
    p=np.asarray(Image.open(pre).convert("RGB").resize((1024,1024))).astype(np.float32)
    mcol=np.zeros((1024,1024,3),np.uint8)
    for lv,c in COL.items(): mcol[lab==lv]=c
    build=(mcol.sum(2)>10)[...,None]
    fused=np.where(build,0.55*p+0.45*mcol,p).astype(np.uint8)
    lk=OUT/"images"/f"{stem}_post.png"
    if not lk.exists(): os.symlink(os.path.abspath(post),lk)
    Image.fromarray(fused).save(OUT/"images"/f"{stem}_fused.png")
    dtype,region=EVMAP[ev]
    rows.append((f"images/{stem}_post.png",f"images/{stem}_fused.png",
                 f"aerial satellite image of {region} after a {dtype}"))
    if len(rows)%500==0: print(f"  {len(rows)}/{N}",flush=True)
    if len(rows)>=N: break
with open(OUT/"metadata_tier3.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["image","edit_image","prompt"]); w.writerows(rows)
from collections import Counter
print("DONE",len(rows),dict(Counter(r[0].split("/")[-1].split("_0")[0] for r in rows)),flush=True)
