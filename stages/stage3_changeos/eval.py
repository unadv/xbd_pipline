import argparse
import json
import runpy
import sys
import enum
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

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


IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate ChangeOS checkpoints with binary change protocol")
    p.add_argument("--config_path", type=str, default="configs/stage3/changeos_cos_r50.py")
    p.add_argument("--dataset_dir", type=str, required=True)
    p.add_argument("--output_json", type=str, required=True)

    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--model_dir", type=str, default=None)
    p.add_argument("--candidate_steps", type=str, default="2000,4000,6000,8000")

    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", type=str, default="auto")

    p.add_argument("--experiment_id", type=str, default="")
    p.add_argument("--fewshot_level", type=str, default="")
    p.add_argument("--seed", type=str, default="")
    p.add_argument("--setting", type=str, default="")
    p.add_argument("--synth_ratio", type=str, default="")
    p.add_argument("--split", type=str, default="test")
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


def _load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def _load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def _normalize_rgb(img: np.ndarray) -> np.ndarray:
    x = img / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x


def _load_model_config(config_path: str):
    path = Path(config_path)
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    payload = runpy.run_path(str(path))
    if "config" not in payload or "model" not in payload["config"]:
        raise ValueError(f"invalid config file: {path}")
    return payload["config"]["model"]


def _build_model(checkpoint_path: Path, device: torch.device, config_path: str) -> torch.nn.Module:
    er.registry.register_all()
    model = er.builder.make_model(_load_model_config(config_path))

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


def _list_pairs(dataset_dir: Path) -> List[Dict[str, Path]]:
    images_dir = dataset_dir / "images"
    targets_dir = dataset_dir / "targets"
    pre_targets = sorted(targets_dir.glob("*_pre_*_target.png"))
    if not pre_targets:
        raise RuntimeError(f"no pre targets found in {targets_dir}")

    pairs = []
    for pre_tgt in pre_targets:
        post_tgt_name = pre_tgt.name.replace("_pre_", "_post_", 1)
        post_tgt = targets_dir / post_tgt_name
        pre_img = images_dir / pre_tgt.name.replace("_target.png", ".png")
        post_img = images_dir / post_tgt_name.replace("_target.png", ".png")
        if not post_tgt.exists() or not pre_img.exists() or not post_img.exists():
            raise FileNotFoundError(
                f"pair missing for {pre_tgt.name}: post_tgt={post_tgt.exists()} pre_img={pre_img.exists()} post_img={post_img.exists()}"
            )
        pairs.append(
            {
                "pre_image": pre_img,
                "post_image": post_img,
                "post_target": post_tgt,
            }
        )
    return pairs


def _metrics(tp: int, fp: int, fn: int, tn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _evaluate_one(
    checkpoint_path: Path,
    dataset_dir: Path,
    device: torch.device,
    threshold: float,
    config_path: str,
) -> Dict[str, float]:
    model = _build_model(checkpoint_path=checkpoint_path, device=device, config_path=config_path)
    pairs = _list_pairs(dataset_dir)

    tp = fp = fn = tn = 0

    with torch.no_grad():
        for pair in pairs:
            pre = _normalize_rgb(_load_rgb(pair["pre_image"]))
            post = _normalize_rgb(_load_rgb(pair["post_image"]))
            gt_post = _load_mask(pair["post_target"])

            if pre.shape != post.shape:
                raise ValueError(f"shape mismatch pre/post: {pair['pre_image']} {pair['post_image']}")

            x_np = np.concatenate([pre, post], axis=2).transpose(2, 0, 1)
            x = torch.from_numpy(x_np).unsqueeze(0).to(device=device, dtype=torch.float32)

            pred = model(x)
            p_loc = pred["t1_semantic_prediction"][:, 0]  # sigmoid prob
            # Classes >= 2 are treated as "damaged" so the evaluator works for
            # both the original 5-class head and collapsed binary-damage heads.
            p_dam = pred["change_prediction"][:, 2:].sum(dim=1)
            p_change = p_loc * p_dam
            pred_bin = p_change >= threshold

            gt_valid = gt_post != 255
            gt_bin = np.isin(gt_post, [2, 3, 4])

            pred_np = pred_bin.squeeze(0).detach().cpu().numpy().astype(bool)
            valid = gt_valid.astype(bool)
            gt = gt_bin.astype(bool)

            tp += int(np.logical_and(pred_np, gt & valid).sum())
            fp += int(np.logical_and(pred_np, np.logical_not(gt) & valid).sum())
            fn += int(np.logical_and(np.logical_not(pred_np), gt & valid).sum())
            tn += int(np.logical_and(np.logical_not(pred_np), np.logical_not(gt) & valid).sum())

    return _metrics(tp, fp, fn, tn)


def _save_json(path: Path, payload: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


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
        key_a = (a["f1"], a["iou"], -row["step"])
        key_b = (b["f1"], b["iou"], -best["step"])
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
        metrics = _evaluate_one(ckpt, dataset_dir, device, args.threshold, args.config_path)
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
            "threshold": args.threshold,
            "metrics": metrics,
        }
        _save_json(output_json, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if not args.model_dir:
        raise ValueError("--model_dir is required when --checkpoint is not set")

    model_dir = Path(args.model_dir).resolve()
    steps = _parse_steps(args.candidate_steps)

    candidates = []
    for step in steps:
        ckpt = model_dir / f"checkpoint-{step}.pth"
        if not ckpt.exists():
            candidates.append(
                {
                    "step": step,
                    "checkpoint": str(ckpt),
                    "status": "missing",
                }
            )
            continue
        metrics = _evaluate_one(ckpt, dataset_dir, device, args.threshold, args.config_path)
        candidates.append(
            {
                "step": step,
                "checkpoint": str(ckpt),
                "status": "ok",
                "metrics": metrics,
            }
        )

    best = _select_best(candidates)
    payload = {
        "mode": "selection",
        "split": args.split,
        "dataset_dir": str(dataset_dir),
        "model_dir": str(model_dir),
        "threshold": args.threshold,
        "candidate_steps": steps,
        "candidates": candidates,
        "best": best,
    }
    _save_json(output_json, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
