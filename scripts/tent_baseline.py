#!/usr/bin/env python3
"""label-free 测试时适配基线:AdaBN(只更新BN统计) / TENT(熵最小化更新BN仿射).
用 torchange ChangeOS(可训练 nn.Module)+ 官方权重,复刻 changeos 包的预处理与 object 投票。

关键自检:mode=none(不适配)必须复现 source-only(Turkey≈0.222)。不通过 → 说明复刻有偏,不报数。

用法: python scripts/tent_baseline.py <event> --mode none|adabn|tent [--limit N]
"""
import sys, argparse, enum
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.io import imread

ROOT = Path("/media/csudxy504/zl/xbd_pipeline_v4")
sys.path.insert(0, str(ROOT))
if not hasattr(enum, "StrEnum"):
    class _S(str, enum.Enum):
        pass
    enum.StrEnum = _S

import ever as er
from ever.module import ResNetEncoder  # noqa: F401  确保 encoder 注册
from torchange.models.changeos import ChangeOS
from torchange.metrics.xview2 import mixed_score

MEAN = torch.tensor([123.675, 116.28, 103.53, 123.675, 116.28, 103.53])[:, None, None]
STD = torch.tensor([58.395, 57.12, 57.375, 58.395, 57.12, 57.375])[:, None, None]


def build_model():
    er.registry.register_all()
    params = dict(
        encoder=dict(type='ResNetEncoder', params=dict(resnet_type='resnet50', pretrained=False, output_stride=32)),
        decoder=dict(in_channels_list=(256, 512, 1024, 2048), out_channels=256, fusion_type='residual_se'),
        head=dict(
            loc_head=dict(in_channels=256, bottlneck_channels=128, num_blocks=1, num_classes=1, upsample_scale=4., deep_head=True),
            dam_head=dict(in_channels=256, bottlneck_channels=128, num_blocks=1, num_classes=5, upsample_scale=4., deep_head=True),
        ),
    )
    model = ChangeOS(params)
    sd = torch.load(ROOT/"weights/changeos/changeos_r50_official_statedict.pth", map_location='cpu')
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[load] missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if len(missing) + len(unexpected) > 0:
        print(f"  missing[:5]={missing[:5]}  unexpected[:5]={unexpected[:5]}", flush=True)
    return model.cuda()


def preprocess(pre, post):
    img = np.concatenate([pre, post], axis=2)
    t = torch.from_numpy(img).permute(2, 0, 1).float()
    t = (t - MEAN) / STD
    return t.unsqueeze(0).cuda()


def infer(model, x):
    out = model(x)
    loc = out.t1_semantic_prediction   # [1,1,H,W] sigmoid
    dam = out.change_prediction        # [1,5,H,W] softmax
    lb, rd = model.head.object_based_infer(loc, dam, logit=False)
    return lb.squeeze().numpy().astype(np.uint8), rd.squeeze().numpy().astype(np.uint8)


def pre_post_list(event):
    img_dir = ROOT/f"data_store/stage3/fewshot/{event}/test/images"
    return sorted(img_dir.glob("*_pre_disaster.png"))


def evaluate(model, event, limit=0):
    img_dir = ROOT/f"data_store/stage3/fewshot/{event}/test/images"
    tgt_dir = ROOT/f"data_store/stage3/fewshot/{event}/test/targets"
    pres = pre_post_list(event)
    if limit:
        pres = pres[:limit]
    loc_op = er.metric.PixelMetric(2, None, logger=None)
    dam_op = er.metric.PixelMetric(5, None, logger=None)
    model.eval()
    with torch.no_grad():
        for pre_fp in pres:
            post_fp = img_dir/pre_fp.name.replace("_pre_", "_post_")
            loc_pred, dam_pred = infer(model, preprocess(imread(pre_fp)[:, :, :3], imread(post_fp)[:, :, :3]))
            gt_loc = imread(tgt_dir/pre_fp.name.replace(".png", "_target.png"))
            gt_dam = imread(tgt_dir/post_fp.name.replace(".png", "_target.png"))
            loc_op.forward(np.where(gt_loc.ravel() > 0, 1, 0), loc_pred.ravel())
            gd = gt_dam.ravel(); valid = (gd != 255) & (gd != 0)
            dam_op.forward(gd[valid], dam_pred.ravel()[valid])
    loc_f1, dam_f1, final_f1, dam_f1s = mixed_score(loc_op.summary_all(), dam_op.summary_all())
    return final_f1, loc_f1, dam_f1, dam_f1s


def set_bn_adapt(model):
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    model.eval()                       # head 保持 eval(否则会走 loss 分支)
    for m in bns:
        m.train()                      # 只让 BN 更新
    return bns


def adabn(model, event):
    bns = set_bn_adapt(model)
    for m in bns:
        m.reset_running_stats(); m.momentum = None   # 累积平均
    img_dir = ROOT/f"data_store/stage3/fewshot/{event}/test/images"
    with torch.no_grad():
        for pre_fp in pre_post_list(event):
            post_fp = img_dir/pre_fp.name.replace("_pre_", "_post_")
            model(preprocess(imread(pre_fp)[:, :, :3], imread(post_fp)[:, :, :3]))


def tent(model, event, lr=1e-3):
    bns = set_bn_adapt(model)
    params = []
    for m in bns:
        m.momentum = None
        if m.weight is not None:
            m.weight.requires_grad_(True); params.append(m.weight)
        if m.bias is not None:
            m.bias.requires_grad_(True); params.append(m.bias)
    opt = torch.optim.Adam(params, lr=lr)
    img_dir = ROOT/f"data_store/stage3/fewshot/{event}/test/images"
    for pre_fp in pre_post_list(event):
        post_fp = img_dir/pre_fp.name.replace("_pre_", "_post_")
        out = model(preprocess(imread(pre_fp)[:, :, :3], imread(post_fp)[:, :, :3]))
        p = out.change_prediction.clamp(1e-6, 1)
        ent = -(p * p.log()).sum(1).mean()
        opt.zero_grad(); ent.backward(); opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("event")
    ap.add_argument("--mode", default="none", choices=["none", "adabn", "tent"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    model = build_model()
    if args.mode == "adabn":
        adabn(model, args.event)
    elif args.mode == "tent":
        tent(model, args.event)
    f, l, d, ds = evaluate(model, args.event, args.limit)
    print(f"\n[{args.event} · {args.mode}] Overall={f:.4f} Loc={l:.4f} Dam={d:.4f} "
          f"per-class={[round(x,4) for x in ds]}", flush=True)


if __name__ == "__main__":
    main()
