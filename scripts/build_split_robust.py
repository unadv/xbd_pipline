#!/usr/bin/env python3
# Split 稳健性: 从19事件全池(9168)用新种子事件分层重抽917 real, 组装 real-only + FLUX-mix 两臂。
# hold/test 与 917 synth 全部固定(软链自 G3 / curve_10pct), 只变"抽到哪些real"。无评测泄漏(hold/test∩池=0已验)。
import sys, glob, math, random, os
from pathlib import Path
from collections import defaultdict

ROOT=Path("/media/csudxy504/zl/xbd_pipeline_v4")
SRC=ROOT/"data_store/stage3/xview2_E1_real_only/train"
G3=ROOT/"data_store/stage3/xview2_G3_real_10pct"
SYN=ROOT/"data_store/stage3/curve_10pct/synth_flux"
OUTROOT=ROOT/"data_store/stage3/split_robust"
N=917
EVENTS=sorted(set(Path(p).name.split('_0')[0] for p in glob.glob(f"{ROOT}/data_store/stage3/xview2_G1_real_1pct/train/images/*_post_disaster.png")))

# 全池 rows(19事件全部瓦片)
rows=[]
for ev in EVENTS:
    for p in (SRC/"targets").glob(f"{ev}_*_post_disaster_target.png"):
        stem=p.name.replace("_post_disaster_target.png","")
        rows.append({"stem":stem,"event_id":ev})
print(f"[build] 全池 rows={len(rows)} (19事件)", flush=True)

def event_stratified_sample(rows,n,seed):
    if n>=len(rows): return list(rows)
    rng=random.Random(seed); by=defaultdict(list)
    for r in rows: by[r["event_id"]].append(r)
    events=sorted(by); total=len(rows); quotas={}; fr=[]; alloc=0
    for e in events:
        g=len(by[e]); exact=n*g/total; base=min(int(math.floor(exact)),g)
        quotas[e]=base; alloc+=base; fr.append((exact-base,e))
    left=n-alloc; fr.sort(reverse=True)
    for _,e in fr:
        if left<=0: break
        if quotas[e]<len(by[e]): quotas[e]+=1; left-=1
    sel=[]; ids=set()
    for e in events:
        k=quotas[e]
        if k<=0: continue
        ch=rng.sample(by[e],k); sel+=ch; ids.update(r["stem"] for r in ch)
    if len(sel)<n:
        rem=[r for r in rows if r["stem"] not in ids]; sel+=rng.sample(rem,n-len(sel))
    elif len(sel)>n:
        sel=rng.sample(sel,n)
    return sel

def lnk(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        try: os.symlink(src,dst)
        except FileExistsError: pass

def build(tag,seed):
    sel=event_stratified_sample(rows,N,seed)
    stems=[r["stem"] for r in sel]
    realDS=OUTROOT/f"real_{tag}"; mixDS=OUTROOT/f"mix_{tag}"
    for DS in (realDS,mixDS):
        for sp in ("train","hold","test"):
            (DS/sp/"images").mkdir(parents=True,exist_ok=True); (DS/sp/"targets").mkdir(parents=True,exist_ok=True)
    # train: 917 real (两臂共用)
    for st in stems:
        for suf in ("pre_disaster.png","post_disaster.png"):
            for DS in (realDS,mixDS): lnk(SRC/"images"/f"{st}_{suf}", DS/"train/images"/f"{st}_{suf}")
        for suf in ("pre_disaster_target.png","post_disaster_target.png"):
            for DS in (realDS,mixDS): lnk(SRC/"targets"/f"{st}_{suf}", DS/"train/targets"/f"{st}_{suf}")
    # mix train: + 917 固定 synth
    for p in (SYN/"images").glob("*.png"): lnk(p, mixDS/"train/images"/p.name)
    for p in (SYN/"targets").glob("*.png"): lnk(p, mixDS/"train/targets"/p.name)
    # hold/test: 固定软链自 G3
    for sp in ("hold","test"):
        for p in (G3/sp/"images").glob("*.png"):
            for DS in (realDS,mixDS): lnk(p, DS/sp/"images"/p.name)
        for p in (G3/sp/"targets").glob("*.png"):
            for DS in (realDS,mixDS): lnk(p, DS/sp/"targets"/p.name)
    nr=len(list((realDS/"train/images").glob("*_post_disaster.png")))
    nm=len(list((mixDS/"train/images").glob("*_post_disaster.png")))
    nh=len(list((realDS/"hold/images").glob("*_post_disaster.png")))
    # 泄漏自检: 新real ∩ hold/test
    holdset=set(p.name.replace("_post_disaster.png","") for p in (G3/"hold/images").glob("*_post_disaster.png"))
    testset=set(p.name.replace("_post_disaster.png","") for p in (G3/"test/images").glob("*_post_disaster.png"))
    leak=len(set(stems)&(holdset|testset))
    print(f"[build] {tag}(seed{seed}): real train={nr}(应917) mix train={nm}(应1834) hold={nh}(应933) real∩eval泄漏={leak}(应0)", flush=True)

if __name__=="__main__":
    for tag,seed in [("splitB",7),("splitC",99)]:
        build(tag,seed)
    print("BUILD-SPLIT-ROBUST-DONE", flush=True)
