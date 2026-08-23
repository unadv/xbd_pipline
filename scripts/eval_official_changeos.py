"""用官方预训练 ChangeOS (TorchScript) 在本地 holdout 上评估，复用项目的 mixed_score。

目的：验证数据预处理 + 评估 metric 是否正确。若官方权重能复现论文级数字，
则问题在训练超参（单卡 BN）；否则说明本地 pipeline 有 bug。
"""
import argparse
import enum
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

import ever as er  # noqa: E402
from torchange.metrics.xview2 import mixed_score  # noqa: E402
import changeos  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold_dir", default=str(ROOT / "data_store/stage3/xview2_E1_real_only/hold"))
    ap.add_argument("--model", default="changeos_r50")
    ap.add_argument("--limit", type=int, default=0, help="0=全部")
    args = ap.parse_args()

    hold = Path(args.hold_dir)
    img_dir, tgt_dir = hold / "images", hold / "targets"

    pre_imgs = sorted(img_dir.glob("*_pre_disaster.png"))
    if args.limit:
        pre_imgs = pre_imgs[: args.limit]
    print(f"评估样本数: {len(pre_imgs)}  模型: {args.model}", flush=True)

    model = changeos.from_name(args.model)

    loc_op = er.metric.PixelMetric(2, None, logger=None)
    dam_op = er.metric.PixelMetric(5, None, logger=None)

    for i, pre_fp in enumerate(pre_imgs):
        post_fp = img_dir / pre_fp.name.replace("_pre_", "_post_")
        pre_t = tgt_dir / pre_fp.name.replace(".png", "_target.png")
        post_t = tgt_dir / post_fp.name.replace(".png", "_target.png")

        pre = imread(pre_fp)[:, :, :3]
        post = imread(post_fp)[:, :, :3]
        loc_pred, dam_pred = model(pre, post)  # uint8, loc 0/1, dam 0-4 (含 object vote)

        gt_loc = imread(pre_t)
        gt_dam = imread(post_t)

        # localization: 二值
        loc_op.forward(np.where(gt_loc.ravel() > 0, 1, 0), loc_pred.ravel())
        # damage: 只在建筑损伤像素 (gt!=0 & gt!=255)
        gd = gt_dam.ravel()
        valid = (gd != 255) & (gd != 0)
        dam_op.forward(gd[valid], dam_pred.ravel()[valid])

        if (i + 1) % 50 == 0:
            print(f"  ...{i+1}/{len(pre_imgs)}", flush=True)

    loc_tb = loc_op.summary_all()
    dam_tb = dam_op.summary_all()
    loc_f1, dam_f1, final_f1, dam_f1s = mixed_score(loc_tb, dam_tb)

    print("\n================ 官方 ChangeOS 评估结果 ================")
    print(f"Overall F1 = {final_f1:.4f}")
    print(f"Localization F1 = {loc_f1:.4f}")
    print(f"Damage F1 = {dam_f1:.4f}")
    print(f"per-class [no-damage, minor, major, destroyed] = "
          f"{dam_f1s[0]:.4f}, {dam_f1s[1]:.4f}, {dam_f1s[2]:.4f}, {dam_f1s[3]:.4f}")


if __name__ == "__main__":
    main()
