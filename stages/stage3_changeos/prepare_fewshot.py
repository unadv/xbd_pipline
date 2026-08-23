#!/usr/bin/env python3
"""few-shot 数据准备(按事件留一 + k-shot 采样)。
对每个目标事件:从源池收集该事件全部 tile → 固定切 test(50%)/pool(50%) →
从 pool 抽 k∈K 个真实标注(×S seed),全部输出 xView2 格式(软链)。
test 同时当 best-checkpoint 验证集。
"""
import os, sys, random
from pathlib import Path

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
SRC = ROOT / "data_store/stage3/xview2_E1_real_only/train"   # 源池(覆盖全部事件)
OUT = ROOT / "data_store/stage3/fewshot"
KS = [1, 5, 10, 20]
SEEDS = [0, 1, 2, 3, 4]
TEST_FRAC = 0.5
EVENTS = ["hurricane-michael", "tuscaloosa-tornado", "santa-rosa-wildfire", "nepal-flooding"]

def link(src, dst):
    src, dst = Path(src), Path(dst)
    if not (dst.exists() or dst.is_symlink()) and src.exists():
        os.symlink(os.path.abspath(src), dst)

def link_pair(stem, dst_split):
    (dst_split/"images").mkdir(parents=True, exist_ok=True)
    (dst_split/"targets").mkdir(parents=True, exist_ok=True)
    for suf in ["_pre_disaster.png", "_post_disaster.png"]:
        link(SRC/"images"/f"{stem}{suf}", dst_split/"images"/f"{stem}{suf}")
    for suf in ["_pre_disaster_target.png", "_post_disaster_target.png"]:
        link(SRC/"targets"/f"{stem}{suf}", dst_split/"targets"/f"{stem}{suf}")

def main(events):
    tgt_dir = SRC/"targets"
    for ev in events:
        stems = sorted(p.name.replace("_post_disaster_target.png","")
                       for p in tgt_dir.glob(f"{ev}_*_post_disaster_target.png"))
        if not stems:
            print(f"[{ev}] 0 tiles, 跳过"); continue
        random.Random(2026).shuffle(stems)        # 固定切分种子
        n_test = int(len(stems)*TEST_FRAC)
        test, pool = stems[:n_test], stems[n_test:]
        evout = OUT/ev
        # 固定 test
        for s in test: link_pair(s, evout/"test")
        # k-shot 采样(从 pool)
        for k in KS:
            for sd in SEEDS:
                if k > len(pool): continue
                shots = random.Random(1000+sd).sample(pool, k)
                for s in shots: link_pair(s, evout/f"k{k}_s{sd}")
        print(f"[{ev}] 共{len(stems)} → test{len(test)} / pool{len(pool)}; "
              f"k-shot dirs: {sum(1 for k in KS for _ in SEEDS if k<=len(pool))}")

if __name__ == "__main__":
    ev = sys.argv[1:] or EVENTS
    main(ev)
