"""使用 object-based inference 重新评估 ChangeOS checkpoint。

ChangeOS 论文（Zheng 2021 RSE）报告的 0.74 final F1 使用 object-level
加权投票推理（cls_weight_list=(8., 38., 25., 11.)），而 torchange 默认
evaluator 用 pixel-level argmax。本脚本加载已训练 checkpoint，使用
ChangeOS.object_based_infer() 重新评估，更贴近论文报告设置。

Usage:
    python scripts/evaluate_changeos_object_based.py \
        --ckpt output/stage3/stage3_paper_strict/E1_real_only/model-best.pth \
        --dataset_dir data_store/stage3/xview2_E1_real_only/hold \
        --config_path configs/stage3/changeos_paper_strict_r50_1024.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 加 vendor torchange 到路径（如有）
vendor = ROOT / "vendor" / "torchange"
if vendor.exists():
    sys.path.insert(0, str(vendor))

import ever as er
import albumentations as A
import albumentations.pytorch
from skimage import measure


def _object_vote(loc, dam, cls_weight_list=(8., 38., 25., 11.)):
    """ChangeOS 论文的 object-based voting：对每个建筑实例按类别权重投票。"""
    damage_cls_list = [1, 2, 3, 4]
    local_mask = loc
    labeled_local, _ = measure.label(local_mask, connectivity=2, background=0, return_num=True)
    region_idlist = np.unique(labeled_local)
    if len(region_idlist) > 1:
        dam_mask = dam
        new_dam = local_mask.copy()
        for region_id in region_idlist:
            if all(local_mask[local_mask == region_id]) == 0:
                continue
            region_dam_count = [
                int(np.sum(dam_mask[labeled_local == region_id] == dam_cls_i)) * cls_weight
                for dam_cls_i, cls_weight in zip(damage_cls_list, cls_weight_list)
            ]
            dam_index = np.argmax(region_dam_count) + 1
            new_dam = np.where(labeled_local == region_id, dam_index, new_dam)
    else:
        new_dam = local_mask.copy()
    return new_dam


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="checkpoint .pth path")
    p.add_argument("--dataset_dir", required=True, help="xView2 split dir (含 images/ targets/)")
    p.add_argument("--config_path", default="configs/stage3/changeos_paper_strict_r50_1024.py")
    p.add_argument("--device", default="cuda")
    p.add_argument("--inference_mode", default="object", choices=["pixel", "object"])
    p.add_argument("--output_json", default=None)
    return p.parse_args()


def load_model(config_path: str, ckpt_path: str, device: str):
    """加载 ChangeOS 模型和权重。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("cfg_module", str(ROOT / config_path))
    cfg_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg_mod)
    config = cfg_mod.config

    from torchange.models.changeos import ChangeOS
    model = ChangeOS(config["model"]["params"])

    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict):
        state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt.get("model") or ckpt
    else:
        state = ckpt
    if isinstance(state, dict):
        new_state = {}
        for k, v in state.items():
            new_k = k[7:] if k.startswith("module.") else k
            new_state[new_k] = v
        missing, unexpected = model.load_state_dict(new_state, strict=False)
        if missing:
            print(f"warning: {len(missing)} missing keys, first: {missing[:3]}")
        if unexpected:
            print(f"warning: {len(unexpected)} unexpected keys, first: {unexpected[:3]}")

    model.eval()
    model.to(device)
    return model


def build_dataloader(dataset_dir: str):
    """构造 xView2 验证 dataloader（绕过 torchange 的 DDP 默认 sampler）。"""
    from torchange.data.xView2 import xView2
    from torch.utils.data import DataLoader
    dataset = xView2(dict(
        dataset_dir=dataset_dir,
        training=False,
        transforms=A.Compose([
            A.Normalize(),
            A.pytorch.ToTensorV2(),
        ]),
        batch_size=1,
        num_workers=2,
    ))
    return DataLoader(dataset, batch_size=1, num_workers=2, shuffle=False)


def evaluate(model, dataloader, device, inference_mode: str):
    """运行 object-based 或 pixel-based 评估。"""
    from torchange.metrics.xview2 import mixed_score, _accumulate_loc, _accumulate_dam
    import logging
    logger = logging.getLogger("eval")

    loc_metric = er.metric.PixelMetric(2, "/tmp/changeos_eval", logger=logger)
    dam_metric = er.metric.PixelMetric(5, "/tmp/changeos_eval", logger=logger)

    for x, y in tqdm(dataloader, desc=f"eval ({inference_mode})"):
        x = x.to(device)
        gt_loc, gt_dam = y["masks"]
        with torch.no_grad():
            pred = model(x)
        loc_logit = pred["t1_semantic_prediction"]
        dam_logit = pred["change_prediction"]

        if inference_mode == "pixel":
            loc_pred = (loc_logit > 0.5).cpu()
            dam_pred = dam_logit.argmax(dim=1, keepdim=True).cpu()
        else:
            loc_pred_np = (loc_logit > 0.5).cpu().squeeze(1).numpy()
            dam_pred_np = dam_logit.argmax(dim=1).cpu().numpy()
            refined_dam = np.zeros_like(dam_pred_np)
            for i in range(loc_pred_np.shape[0]):
                refined_dam[i] = _object_vote(loc_pred_np[i], dam_pred_np[i])
            loc_pred = torch.from_numpy(loc_pred_np.astype(np.uint8)).unsqueeze(1)
            dam_pred = torch.from_numpy(refined_dam.astype(np.int64)).unsqueeze(1)

        # single-map constraint: 只对定位为建筑的像素保留损毁分类
        dam_pred = loc_pred * dam_pred

        _accumulate_loc(loc_metric, gt_loc, loc_pred)
        _accumulate_dam(dam_metric, gt_dam, dam_pred)

    loc_tb = loc_metric.summary_all()
    dam_tb = dam_metric.summary_all()
    loc_f1, dam_f1, final_f1, dam_f1s = mixed_score(loc_tb, dam_tb)

    return {
        "loc_f1": float(loc_f1),
        "dam_f1": float(dam_f1),
        "final_f1": float(final_f1),
        "f1_no_damage": float(dam_f1s[0]),
        "f1_minor": float(dam_f1s[1]),
        "f1_major": float(dam_f1s[2]),
        "f1_destroyed": float(dam_f1s[3]),
    }


def main():
    args = parse_args()
    print(f"loading model from {args.ckpt}...")
    model = load_model(args.config_path, args.ckpt, args.device)
    print(f"building dataloader from {args.dataset_dir}...")
    dl = build_dataloader(args.dataset_dir)
    print(f"running evaluation ({args.inference_mode}-based inference)...")
    scores = evaluate(model, dl, args.device, args.inference_mode)
    print()
    print(f"=== {args.inference_mode}-based inference results ===")
    for k, v in scores.items():
        print(f"  {k:20s}: {v:.4f}")
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(scores, indent=2))
        print(f"saved to {args.output_json}")


if __name__ == "__main__":
    main()
