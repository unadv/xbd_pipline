import argparse
import enum
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import albumentations as A
import albumentations.pytorch
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
VENDOR_TORCHANGE = ROOT / "vendor" / "torchange"
if str(VENDOR_TORCHANGE) not in sys.path:
    sys.path.insert(0, str(VENDOR_TORCHANGE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not hasattr(enum, "StrEnum"):
    class _CompatStrEnum(str, enum.Enum):
        pass
    enum.StrEnum = _CompatStrEnum

import ever as er
import torchange.models.changeos  # noqa: F401
import torchange.data.xView2  # noqa: F401
from torchange.data.xView2 import xView2
from torchange.metrics.xview2 import _accumulate_dam, _accumulate_loc, mixed_score


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate ChangeOS with xView2 official-style final_f1")
    p.add_argument("--dataset_dir", type=str, required=True)
    p.add_argument("--output_json", type=str, required=True)

    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--model_dir", type=str, default=None)
    p.add_argument("--candidate_steps", type=str, default="2000,4000,6000,8000")

    p.add_argument("--split", type=str, default="hold")
    p.add_argument("--inference_mode", type=str, default="object", choices=["object", "pixel"])
    p.add_argument("--device", type=str, default="auto")

    p.add_argument("--experiment_id", type=str, default="")
    p.add_argument("--fewshot_level", type=str, default="")
    p.add_argument("--seed", type=str, default="")
    p.add_argument("--setting", type=str, default="")
    p.add_argument("--synth_ratio", type=str, default="")
    return p.parse_args()


def _parse_steps(text: str) -> List[int]:
    out = []
    for token in text.split(","):
        token = token.strip()
        if token:
            out.append(int(token))
    if not out:
        raise ValueError("empty candidate steps")
    return sorted(set(out))


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_model(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    er.registry.register_all()
    model = er.builder.make_model(
        dict(
            type="ChangeOS",
            params=dict(
                encoder=dict(
                    type="ResNetEncoder",
                    params=dict(
                        resnet_type="resnet50",
                        pretrained=True,
                        output_stride=32,
                    ),
                ),
                decoder=dict(
                    in_channels_list=(256, 512, 1024, 2048),
                    out_channels=256,
                    fusion_type="residual_se",
                ),
                head=dict(
                    loc_head=dict(
                        in_channels=256,
                        bottlneck_channels=128,
                        num_blocks=1,
                        num_classes=1,
                        upsample_scale=4.0,
                        deep_head=True,
                    ),
                    dam_head=dict(
                        in_channels=256,
                        bottlneck_channels=128,
                        num_blocks=1,
                        num_classes=5,
                        upsample_scale=4.0,
                        deep_head=True,
                    ),
                ),
            ),
        )
    )

    payload = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(payload, dict) and "model" in payload:
        state_dict = payload["model"]
    elif isinstance(payload, dict) and "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
    else:
        state_dict = payload

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def _make_dataloader(dataset_dir: Path):
    dataset = xView2(
        dict(
            dataset_dir=str(dataset_dir),
            training=False,
            transforms=A.Compose(
                [
                    A.Normalize(),
                    A.pytorch.ToTensorV2(),
                ]
            ),
            batch_size=1,
            num_workers=0,
            sampler_type="sequence",
        )
    )
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )


def _logger() -> logging.Logger:
    logger = logging.getLogger("stage3_changeos_eval_xview2")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


@torch.no_grad()
def _evaluate_one(
    checkpoint_path: Path,
    dataset_dir: Path,
    split: str,
    device: torch.device,
    inference_mode: str,
) -> Dict[str, float]:
    logger = _logger()
    model = _build_model(checkpoint_path=checkpoint_path, device=device)
    dataloader = _make_dataloader(dataset_dir)

    loc_metric_op = er.metric.PixelMetric(2, None, logger=logger)
    damage_metric_op = er.metric.PixelMetric(5, None, logger=logger)

    for x, y in dataloader:
        x = x.to(device)
        gt_loc, gt_dam = y["masks"]
        pred = model(x)

        loc_prob = pred["t1_semantic_prediction"]
        dam_prob = pred["change_prediction"]

        if inference_mode == "object":
            loc_pred, dam_pred = model.head.object_based_infer(loc_prob, dam_prob, logit=False)
        else:
            loc_pred = loc_prob > 0.5
            dam_pred = dam_prob.argmax(dim=1)

        # xView2 official scoring applies a single-map constraint.
        dam_pred = loc_pred.to(dam_pred.device) * dam_pred

        _accumulate_loc(loc_metric_op, gt_loc, loc_pred)
        _accumulate_dam(damage_metric_op, gt_dam, dam_pred)

    loc_tb = loc_metric_op.summary_all()
    dam_tb = damage_metric_op.summary_all()
    loc_f1, dam_f1, final_f1, dam_f1s = mixed_score(loc_tb, dam_tb)

    return {
        "loc_f1": loc_f1,
        "dam_f1": dam_f1,
        "final_f1": final_f1,
        "non": dam_f1s[0],
        "minor": dam_f1s[1],
        "major": dam_f1s[2],
        "destroyed": dam_f1s[3],
    }


def _save_json(path: Path, payload: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_builtin(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def _to_builtin(obj):
    if isinstance(obj, dict):
        return {k: _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, tuple):
        return [_to_builtin(v) for v in obj]
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return obj


def _select_best(candidates: List[Dict]) -> Dict:
    best = None
    for row in candidates:
        if row.get("status") != "ok":
            continue
        if best is None:
            best = row
            continue
        a = row["metrics"]
        b = best["metrics"]
        key_a = (a["final_f1"], a["dam_f1"], a["loc_f1"], -row["step"])
        key_b = (b["final_f1"], b["dam_f1"], b["loc_f1"], -best["step"])
        if key_a > key_b:
            best = row
    if best is None:
        raise RuntimeError("no valid candidate checkpoints")
    return best


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    output_json = Path(args.output_json).resolve()
    device = _resolve_device(args.device)

    if args.checkpoint:
        ckpt = Path(args.checkpoint).resolve()
        metrics = _evaluate_one(
            checkpoint_path=ckpt,
            dataset_dir=dataset_dir,
            split=args.split,
            device=device,
            inference_mode=args.inference_mode,
        )
        payload = {
            "mode": "single",
            "experiment_id": args.experiment_id,
            "fewshot_level": args.fewshot_level,
            "seed": args.seed,
            "setting": args.setting,
            "synth_ratio": args.synth_ratio,
            "split": args.split,
            "dataset_dir": str(dataset_dir),
            "checkpoint": str(ckpt),
            "inference_mode": args.inference_mode,
            "metrics": metrics,
        }
        _save_json(output_json, payload)
        print(json.dumps(_to_builtin(payload), indent=2, ensure_ascii=False))
        return

    if not args.model_dir:
        raise ValueError("either --checkpoint or --model_dir is required")

    model_dir = Path(args.model_dir).resolve()
    candidates = []
    for step in _parse_steps(args.candidate_steps):
        ckpt = model_dir / f"checkpoint-{step}.pth"
        row = {"step": step, "checkpoint": str(ckpt)}
        if not ckpt.exists():
            row["status"] = "missing"
        else:
            row["status"] = "ok"
            row["metrics"] = _evaluate_one(
                checkpoint_path=ckpt,
                dataset_dir=dataset_dir,
                split=args.split,
                device=device,
                inference_mode=args.inference_mode,
            )
        candidates.append(row)

    payload = {
        "mode": "selection",
        "split": args.split,
        "dataset_dir": str(dataset_dir),
        "model_dir": str(model_dir),
        "inference_mode": args.inference_mode,
        "candidate_steps": _parse_steps(args.candidate_steps),
        "candidates": candidates,
        "best": _select_best(candidates),
    }
    _save_json(output_json, payload)
    print(json.dumps(_to_builtin(payload), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
