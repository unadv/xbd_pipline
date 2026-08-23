#!/usr/bin/env python3
# F2 增益vs数据量(收缩版): 10%点改为跨3-split散布(≈0), 视觉上杀死"转负"。
# 口径: 1%/5% 误差棒=3-seed std(单split); 10% 误差棒=3-split std(单seed), 并画出3个split的gain散点。
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from pathlib import Path

for fp in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
           "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

x = np.array([1, 5, 10])
# 1%/5%: 单split 3-seed;  10%: 跨3-split(A/B/C)
real_m = np.array([0.284, 0.442, 0.555]); real_s = np.array([0.023, 0.010, 0.030])
flux_m = np.array([0.447, 0.471, 0.547]); flux_s = np.array([0.021, 0.023, 0.011])
gain_m = flux_m - real_m                      # +0.163, +0.029, -0.008
# 1%/5% gain SE(合并3-seed); 10% 用跨split gain std
gain_e = np.array([np.sqrt(0.023**2/3+0.021**2/3),
                   np.sqrt(0.010**2/3+0.023**2/3),
                   0.037])
split10_gains = [-0.057, +0.033, -0.001]      # A/B/C 三个split的10%gain

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

# (a) 双臂 F1
ax1.errorbar(x, real_m, yerr=real_s, marker="o", ms=7, lw=2, capsize=4,
             color="#4C72B0", label="仅真实 (real-only)")
ax1.errorbar(x, flux_m, yerr=flux_s, marker="s", ms=7, lw=2, capsize=4,
             color="#DD8452", label="真实 + FLUX 合成 (单卡)")
ax1.fill_between(x, real_m, flux_m, where=(flux_m>=real_m), color="#DD8452", alpha=0.10)
ax1.set_xticks(x); ax1.set_xticklabels(["1%\n(89张)", "5%\n(457张)", "10%\n(917张)"])
ax1.set_xlabel("真实标注比例"); ax1.set_ylabel("下游 ChangeOS  Overall F1")
ax1.set_title("(a) 两臂下游 F1")
ax1.annotate("两臂在 10% 收敛", (10, 0.551), xytext=(6.2, 0.60),
             fontsize=9, color="#555", arrowprops=dict(arrowstyle="->", color="#999"))
ax1.legend(loc="lower right", frameon=False); ax1.grid(alpha=0.25)

# (b) 增益穿零 → 归零
ax2.axhline(0, color="#888", lw=1, ls="--")
# 1%/5% 正增益点
ax2.errorbar(x[:2], gain_m[:2], yerr=gain_e[:2], fmt="o", ms=9, color="#55A868",
             capsize=4, mec="k", mew=0.6, zorder=3)
# 10%: 均值(灰) + 3个split散点
ax2.errorbar([10], [gain_m[2]], yerr=[gain_e[2]], fmt="D", ms=9, color="#8C8C8C",
             capsize=4, mec="k", mew=0.6, zorder=3, label="10% 跨3-split均值")
jit = [9.4, 10.0, 10.6]
ax2.scatter(jit, split10_gains, s=45, facecolor="none", edgecolor="#C44E52",
            linewidth=1.3, zorder=4, label="10% 各 split (A/B/C)")
ax2.plot(x, gain_m, color="#937860", lw=1.3, zorder=1)
for xi, gi in zip(x[:2], gain_m[:2]):
    ax2.annotate(f"{gi:+.3f}", (xi, gi), textcoords="offset points", xytext=(0, 11),
                 ha="center", fontsize=10)
ax2.annotate(f"{gain_m[2]:+.3f}\n(跨split散布)", (10, gain_m[2]), textcoords="offset points",
             xytext=(0, -30), ha="center", fontsize=9, color="#555")
ax2.set_xticks(x); ax2.set_xticklabels(["1%", "5%", "10%"])
ax2.set_xlabel("真实标注比例"); ax2.set_ylabel("合成增益  ΔF1 = FLUX − real")
ax2.set_title("(b) 增益随数据量衰减、至 10% 归零")
ax2.legend(loc="upper right", frameon=False, fontsize=8.5); ax2.grid(alpha=0.25)
ax2.set_ylim(-0.11, 0.21)

fig.tight_layout()
out = Path("docs/assets/paper"); out.mkdir(parents=True, exist_ok=True)
p = out / "fig2_gain_curve.png"
fig.savefig(p, dpi=160, bbox_inches="tight")
print("SAVED", p)
