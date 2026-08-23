#!/usr/bin/env python3
"""Z-Image 过夜训练评测:loss 曲线(tensorboard) + FID 曲线(生成 vs 真实xBD灾后) + 样例对比图。
在 zimage env 跑(需 pytorch-fid, matplotlib, tensorboard)。"""
import glob
from pathlib import Path
import numpy as np

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
EVAL = ROOT / "outputs/zimage_eval"
REAL = str(ROOT / "data_store/zimage_bda/eval/real_post")
TB = ROOT / "models/train/zimage_bda_overnight/tensorboard_log"

# ---- 1) loss 曲线(tensorboard)----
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

# ---- 2) FID 曲线 ----
from pytorch_fid.fid_score import calculate_fid_given_paths
order = ["baseline"] + [f"epoch{i}" for i in range(5)]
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

# ---- 3) 画 loss + FID ----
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
ax[0].set_title("Z-Image LoRA training loss (BDA post)")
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

# ---- 4) 样例对比图: baseline vs 末轮 vs 真实 ----
from PIL import Image, ImageDraw
def load(name, k=6):
    ims = sorted((EVAL / name).glob("*.png"))[:k]
    return [Image.open(i).convert("RGB").resize((256, 256)) for i in ims]
rows = []
if (EVAL / "baseline").exists(): rows.append(("baseline (Z-Image, no LoRA)", load("baseline")))
last = names[-1] if names and names[-1] != "baseline" else None
if last: rows.append((f"{last} (LoRA)", load(last)))
rows.append(("real xBD post", [Image.open(i).convert("RGB").resize((256, 256)) for i in sorted(Path(REAL).glob("*.png"))[:6]]))
if rows:
    W = 6; H = len(rows)
    cv = Image.new("RGB", (140 + W * 256, H * 256), "white"); d = ImageDraw.Draw(cv)
    for r, (lab, ims) in enumerate(rows):
        d.text((5, r * 256 + 118), lab, fill="black")
        for c, im in enumerate(ims): cv.paste(im, (140 + c * 256, r * 256))
    cv.save(EVAL / "samples.png"); print("saved", EVAL / "samples.png")

# ---- 结论摘要 ----
print("\n===== 摘要 =====")
if loss_vals: print(f"loss: {loss_vals[0]:.4f} -> {loss_vals[-1]:.4f}")
for nm, fd in zip(names, fids): print(f"  FID {nm}: {fd:.2f}")
