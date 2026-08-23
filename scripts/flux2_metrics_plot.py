#!/usr/bin/env python3
"""FLUX.2 edit LoRA 过夜训练评测:loss(tensorboard) + FID(生成灾后 vs 真实xBD灾后)
+ 样例四联(pre | 融合条件 | 生成 | 真实)。在 zimage env 跑。"""
import glob
from pathlib import Path
import numpy as np

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
EVAL = ROOT / "outputs/flux2_eval"
REAL = str(ROOT / "data_store/flux2_bda/eval/real_post")
PRE  = ROOT / "data_store/flux2_bda/eval/pre"
FUSED = ROOT / "data_store/flux2_bda/eval/fused"
TB = ROOT / "models/train/flux2_bda_overnight/tensorboard_log"

# ---- 1) loss(tensorboard)----
loss_steps, loss_vals = [], []
try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    evs = glob.glob(str(TB / "**/events*"), recursive=True)
    if evs:
        ea = EventAccumulator(evs[0]); ea.Reload()
        scal = ea.Tags().get("scalars", [])
        lt = [t for t in scal if "loss" in t.lower()] or scal
        if lt:
            for s in ea.Scalars(lt[0]):
                loss_steps.append(s.step); loss_vals.append(s.value)
        print(f"loss: tag={lt[0] if lt else None}, {len(loss_vals)} pts")
except Exception as e:
    print("loss parse failed:", e)

# ---- 2) FID ----
from pytorch_fid.fid_score import calculate_fid_given_paths
order = ["baseline"] + [f"epoch{i}" for i in range(3)]
names, fids = [], []
for nm in order:
    d = EVAL / nm
    if not d.exists() or len(list(d.glob("*.png"))) < 10:
        continue
    try:
        fid = calculate_fid_given_paths([REAL, str(d)], 50, "cuda", 64)
        names.append(nm); fids.append(fid); print(f"FID {nm}: {fid:.2f}", flush=True)
    except Exception as e:
        print(f"FID {nm} failed:", e)

# ---- 3) loss + FID 图 ----
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
if loss_vals:
    ax[0].plot(loss_steps, loss_vals, lw=0.6, alpha=0.5, label="raw")
    if len(loss_vals) > 30:
        k = max(1, len(loss_vals) // 60)
        sm = np.convolve(loss_vals, np.ones(k) / k, mode="valid")
        ax[0].plot(loss_steps[:len(sm)], sm, "r", lw=2, label="smoothed")
    ax[0].legend()
ax[0].set_title("FLUX.2 edit LoRA training loss (pre+mask -> post)")
ax[0].set_xlabel("step"); ax[0].set_ylabel("loss"); ax[0].grid(alpha=.3)
if fids:
    ax[1].plot(range(len(fids)), fids, "o-", lw=2, color="#2a7")
    for i, v in enumerate(fids):
        ax[1].annotate(f"{v:.1f}", (i, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels(names, rotation=30)
ax[1].set_title("FID(generated vs real xBD post)  — lower = better")
ax[1].set_ylabel("FID (dims=64)"); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(EVAL / "convergence.png", dpi=130)
print("saved", EVAL / "convergence.png")

# ---- 4) 样例四联: pre | 融合条件 | 生成(末轮) | 真实 ----
from PIL import Image, ImageDraw
best = names[-1] if names and names[-1] != "baseline" else (names[0] if names else None)
if best:
    stems = [p.stem for p in sorted((EVAL / best).glob("*.png"))[:6]]
    cols = [("pre", PRE), ("condition (pre+mask)", FUSED), (f"generated ({best})", EVAL / best), ("real post", Path(REAL))]
    W = len(cols); H = len(stems)
    cv = Image.new("RGB", (W * 256, H * 256 + 24), "white"); d = ImageDraw.Draw(cv)
    for c, (lab, dd) in enumerate(cols):
        d.text((c * 256 + 6, 6), lab, fill="black")
    for r, st in enumerate(stems):
        for c, (lab, dd) in enumerate(cols):
            fp = dd / f"{st}.png"
            if fp.exists():
                cv.paste(Image.open(fp).convert("RGB").resize((256, 256)), (c * 256, 24 + r * 256))
    cv.save(EVAL / "samples.png"); print("saved", EVAL / "samples.png")

print("\n===== 摘要 =====")
if loss_vals: print(f"loss: {loss_vals[0]:.4f} -> {loss_vals[-1]:.4f}")
for nm, fd in zip(names, fids): print(f"  FID {nm}: {fd:.2f}")
