#!/usr/bin/env python3
"""翻号相图:Δfinal_f1 = (增强 − 纯真实) vs 训练样本量 n_r。
自动从 output/stage3/stage3_paper_strict_bn/<exp>/hold_tracked_scores.csv 读各 run 最佳分。
copy-paste(d≈0)与反事实(d大)两条线;理论预言 copy-paste 全正且 n_r↓ 增益↑。
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
RUNDIR = ROOT / "output/stage3/stage3_paper_strict_bn"

# n_r(真实样本量) -> {variant: exp_id}
GRID = {
    89:  {"real": "G1_real_1pct", "copypaste": "G1cp_89",  "counterfactual": "G1p_hq89"},
    917: {"real": "G3_real_10pct", "copypaste": "G3cp_917", "counterfactual": "G3p_hq917"},
}
PCT = {89: "1%", 917: "10%"}


def best_final(exp):
    csvp = RUNDIR / exp / "hold_tracked_scores.csv"
    if not csvp.exists():
        return None
    best = None
    with open(csvp) as f:
        for r in csv.DictReader(f):
            v = float(r["hold/final_f1"])
            if best is None or v > best:
                best = v
    return best


def main():
    print(f"{'n_r':>6} {'real':>8} {'copy-paste':>12} {'Δcp':>8} {'counterfact':>12} {'Δcf':>8}")
    rows = []
    for n in sorted(GRID):
        r = best_final(GRID[n]["real"])
        cp = best_final(GRID[n]["copypaste"])
        cf = best_final(GRID[n]["counterfactual"])
        dcp = (cp - r) if (cp and r) else None
        dcf = (cf - r) if (cf and r) else None
        rows.append((n, r, cp, cf, dcp, dcf))
        fmt = lambda x: f"{x:.4f}" if x is not None else "  --  "
        fmt2 = lambda x: f"{x:+.4f}" if x is not None else "  --  "
        print(f"{n:>6} {fmt(r):>8} {fmt(cp):>12} {fmt2(dcp):>8} {fmt(cf):>12} {fmt2(dcf):>8}")

    ns = [x[0] for x in rows]
    dcp = [x[4] for x in rows]
    dcf = [x[5] for x in rows]

    fig, ax = plt.subplots(figsize=(7, 5))
    xc = [n for n, d in zip(ns, dcp) if d is not None]
    yc = [d for d in dcp if d is not None]
    xf = [n for n, d in zip(ns, dcf) if d is not None]
    yf = [d for d in dcf if d is not None]
    if xc:
        ax.plot(xc, yc, "o-", color="#1f9d55", lw=2, ms=9, label="copy-paste (d≈0)")
        for x, y in zip(xc, yc):
            ax.annotate(f"{y:+.3f}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", color="#1f9d55")
    if xf:
        ax.plot(xf, yf, "s--", color="#c0392b", lw=2, ms=9, label="counterfactual (d large)")
        for x, y in zip(xf, yf):
            ax.annotate(f"{y:+.3f}", (x, y), textcoords="offset points", xytext=(0, -16), ha="center", color="#c0392b")
    ax.axhline(0, color="k", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{PCT.get(n,'')}\n(n_r={n})" for n in ns])
    ax.set_xlabel("training real samples  $n_r$  (log)")
    ax.set_ylabel(r"$\Delta\,F_1^{\mathrm{final}}$  (aug $-$ real-only)")
    ax.set_title("Sign-flip phase diagram: synthetic gain vs sample size")
    ax.legend()
    ax.grid(alpha=0.3)
    out = ROOT / "docs/experiments/phase_diagram.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"\n[plot] {out}")


if __name__ == "__main__":
    main()
