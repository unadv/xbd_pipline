import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stages.stage3_change_det.dataset import Stage3ChangeDataset
from stages.stage3_change_det.model import TinyChangeUNet


def _load_config(path: Optional[str]) -> Dict:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("config must be a YAML mapping")
    return data


def _build_parser(config_defaults: Dict) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage3 change detection evaluation")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--manifest_path", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--project_root", type=str, default=str(ROOT))

    p.add_argument("--image_size", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--mixed_precision", type=str, choices=["no", "fp16", "bf16"], default="no")
    p.add_argument("--device", type=str, default="auto")

    p.add_argument("--experiment_id", type=str, default="")
    p.add_argument("--fewshot_level", type=str, default="")
    p.add_argument("--seed", type=str, default="")
    p.add_argument("--setting", type=str, default="")
    p.add_argument("--synth_ratio", type=str, default="")

    valid_keys = {a.dest for a in p._actions}
    defaults = {k: v for k, v in config_defaults.items() if k in valid_keys}
    p.set_defaults(**defaults)
    return p


def parse_args():
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--config", type=str, default=None)
    cfg_args, _ = probe.parse_known_args()
    cfg = _load_config(cfg_args.config)
    parser = _build_parser(cfg)
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _binary_confusion(logits: torch.Tensor, target: torch.Tensor, threshold: float):
    probs = torch.sigmoid(logits)
    pred = probs >= threshold
    gt = target >= 0.5
    tp = int((pred & gt).sum().item())
    fp = int((pred & (~gt)).sum().item())
    fn = int(((~pred) & gt).sum().item())
    tn = int(((~pred) & (~gt)).sum().item())
    return tp, fp, fn, tn


def _metrics_from_confusion(tp: int, fp: int, fn: int, tn: int):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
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


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def evaluate(args):
    device = resolve_device(args.device)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    ckpt_args = ckpt.get("args", {})
    base_channels = int(ckpt_args.get("base_channels", 32))

    model = TinyChangeUNet(in_channels=6, base_channels=base_channels)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    ds = Stage3ChangeDataset(
        manifest_path=args.manifest_path,
        image_size=args.image_size,
        augment=False,
        project_root=args.project_root,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    amp_enabled = device.type == "cuda" and args.mixed_precision in {"fp16", "bf16"}
    amp_dtype = torch.float16 if args.mixed_precision == "fp16" else torch.bfloat16

    tp = fp = fn = tn = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="eval", leave=False):
            x = batch["input_tensor"].to(device=device, non_blocking=True)
            y = batch["target_mask"].to(device=device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(x)
            btp, bfp, bfn, btn = _binary_confusion(logits, y, args.threshold)
            tp += btp
            fp += bfp
            fn += bfn
            tn += btn

    metrics = _metrics_from_confusion(tp, fp, fn, tn)
    payload = {
        "experiment_id": args.experiment_id,
        "fewshot_level": args.fewshot_level,
        "seed": args.seed,
        "setting": args.setting,
        "synth_ratio": args.synth_ratio,
        "manifest_path": args.manifest_path,
        "checkpoint": args.checkpoint,
        "threshold": args.threshold,
        "metrics": metrics,
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "metrics.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main():
    args = parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
