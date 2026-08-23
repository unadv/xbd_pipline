"""用官方 changeos_r50 给反事实合成样本打"可识别度"质量分（R-Filter 思路）。

对每个合成样本 (pre, synthetic_post)：
  1. 官方权重推理 → 损毁预测 dam_pred (object-vote 后, 0-4)
  2. 改造区域 = modified_target 为损毁(2/3/4) 且 original 为完好(1)
  3. 质量分：改造区域内官方"认出损毁"(dam_pred>=2)的像素比例 (recog)
            + 等级精确一致比例 (exact，参考)
认得越清楚 → 合成损毁外观越真实可信 → 质量越高。
输出 csv，可据此选 top-N 高质量合成样本。
"""
import argparse
import enum
import json
import sys
from pathlib import Path

import numpy as np
from skimage.io import imread

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if not hasattr(enum, "StrEnum"):
    class _S(str, enum.Enum):
        pass
    enum.StrEnum = _S

import changeos  # noqa: E402

COLOR_TO_CLS = {(0,0,0):0,(180,169,150):1,(12,185,193):2,(244,137,36):3,(248,90,64):4}


def load_target(p):
    img = imread(p)
    if img.ndim == 2:
        return img.astype(np.uint8)
    arr = img[:, :, :3]
    out = np.zeros(arr.shape[:2], np.uint8)
    for c, k in COLOR_TO_CLS.items():
        out[np.all(arr == np.array(c), axis=2)] = k
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data_store/stage3/synthetic_counterfactual/manifest.jsonl")
    ap.add_argument("--out_csv", default="data_store/stage3/synth_quality_scores.csv")
    ap.add_argument("--min_changed_px", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    recs = [json.loads(l) for l in (ROOT / args.manifest).read_text().splitlines() if l.strip()]
    if args.limit:
        recs = recs[: args.limit]
    print(f"合成样本数: {len(recs)}，加载官方 changeos_r50...", flush=True)
    model = changeos.from_name("changeos_r50")

    rows = []
    for i, r in enumerate(recs):
        try:
            pre = imread(ROOT / r["pre_path"])[:, :, :3]
            post = imread(ROOT / r["synthetic_post_path"])[:, :, :3]
            loc, dam = model(pre, post)  # dam: 0-4, object-vote 后
            mod = load_target(ROOT / r["modified_target_path"])
            org = load_target(ROOT / r["original_target_path"])
            changed = (mod >= 2) & (org == 1)
            n = int(changed.sum())
            if n < args.min_changed_px:
                recog = exact = 0.0
            else:
                dch = dam[changed]
                recog = float((dch >= 2).mean())                 # 认出"损毁"
                exact = float((dch == mod[changed]).mean())       # 等级精确一致
            rows.append((r["image_id"], n, recog, exact))
        except Exception as exc:
            print(f"[err] {r.get('image_id')}: {exc}", flush=True)
            rows.append((r.get("image_id", "?"), 0, 0.0, 0.0))
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(recs)}", flush=True)

    out = ROOT / args.out_csv
    with out.open("w") as f:
        f.write("image_id,n_changed_px,recog_score,exact_score\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]:.4f},{r[3]:.4f}\n")
    scores = np.array([r[2] for r in rows])
    print(f"\n已写 {out}")
    print(f"recog 分布: mean={scores.mean():.3f}, "
          f"p10={np.percentile(scores,10):.3f}, p50={np.percentile(scores,50):.3f}, "
          f"p90={np.percentile(scores,90):.3f}")
    print(f"若选 top-917：阈值 recog >= {np.sort(scores)[::-1][916]:.3f}" if len(scores) >= 917 else "")


if __name__ == "__main__":
    main()
