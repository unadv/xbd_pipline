import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl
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
    p = argparse.ArgumentParser(description="Stage3 change detection training")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--train_manifest", type=str, required=True)
    p.add_argument("--val_manifest", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--project_root", type=str, default=str(ROOT))

    p.add_argument("--image_size", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--num_epochs", type=int, default=20)
    p.add_argument("--max_train_steps", type=int, default=None)
    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--pos_weight", type=float, default=None)

    p.add_argument("--base_channels", type=int, default=32)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mixed_precision", type=str, choices=["no", "fp16", "bf16"], default="no")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--save_every", type=int, default=1)

    valid_keys = {a.dest for a in p._actions}
    defaults = {k: v for k, v in config_defaults.items() if k in valid_keys}
    p.set_defaults(**defaults)
    return p


def parse_args():
    config_probe = argparse.ArgumentParser(add_help=False)
    config_probe.add_argument("--config", type=str, default=None)
    cfg_args, _ = config_probe.parse_known_args()
    cfg = _load_config(cfg_args.config)
    parser = _build_parser(cfg)
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _binary_confusion(logits: torch.Tensor, target: torch.Tensor, threshold: float) -> Tuple[int, int, int, int]:
    probs = torch.sigmoid(logits)
    pred = probs >= threshold
    gt = target >= 0.5

    tp = int((pred & gt).sum().item())
    fp = int((pred & (~gt)).sum().item())
    fn = int(((~pred) & gt).sum().item())
    tn = int(((~pred) & (~gt)).sum().item())
    return tp, fp, fn, tn


def _metrics_from_confusion(tp: int, fp: int, fn: int, tn: int) -> Dict[str, float]:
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


def estimate_pos_weight(manifest_path: str, project_root: str, max_samples: int = 512) -> float:
    rows = read_jsonl(manifest_path)
    if not rows:
        return 1.0

    if len(rows) > max_samples:
        rng = random.Random(0)
        rows = rng.sample(rows, max_samples)

    pos = 0
    total = 0
    root = Path(project_root).resolve()
    for row in rows:
        label_path = Path(row["label_mask"])
        if not label_path.is_absolute():
            label_path = root / label_path
        mask = torch.tensor(list(Image.open(label_path).convert("L").getdata()), dtype=torch.uint8)
        total += int(mask.numel())
        pos += int(((mask == 2) | (mask == 3) | (mask == 4)).sum().item())

    neg = max(total - pos, 1)
    pos = max(pos, 1)
    return float(neg / pos)


def build_dataloaders(args):
    train_ds = Stage3ChangeDataset(
        manifest_path=args.train_manifest,
        image_size=args.image_size,
        augment=True,
        project_root=args.project_root,
    )
    val_ds = Stage3ChangeDataset(
        manifest_path=args.val_manifest,
        image_size=args.image_size,
        augment=False,
        project_root=args.project_root,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def run_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion,
    device: torch.device,
    threshold: float,
    optimizer: Optional[torch.optim.Optimizer],
    amp_enabled: bool,
    amp_dtype,
    grad_clip: float,
) -> Dict:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_batches = 0
    tp = fp = fn = tn = 0

    context = torch.enable_grad if is_train else torch.no_grad
    with context():
        pbar = tqdm(loader, desc="train" if is_train else "val", leave=False)
        for batch in pbar:
            x = batch["input_tensor"].to(device=device, non_blocking=True)
            y = batch["target_mask"].to(device=device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(x)
                loss = criterion(logits, y)

            if is_train:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            batch_tp, batch_fp, batch_fn, batch_tn = _binary_confusion(logits.detach(), y, threshold)
            tp += batch_tp
            fp += batch_fp
            fn += batch_fn
            tn += batch_tn

            total_loss += float(loss.item())
            total_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    metrics = _metrics_from_confusion(tp, fp, fn, tn)
    metrics["loss"] = total_loss / max(total_batches, 1)
    return metrics


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def train(args):
    set_seed(args.seed)
    device = resolve_device(args.device)

    out_root = Path(args.output_dir)
    ckpt_dir = out_root / "checkpoints"
    final_dir = out_root / "final"
    logs_dir = out_root / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    model = TinyChangeUNet(in_channels=6, base_channels=args.base_channels).to(device)

    pos_weight = args.pos_weight
    if pos_weight is None:
        # Auto-estimate pos_weight from train labels when user does not specify it.
        pos_weight = estimate_pos_weight(args.train_manifest, args.project_root)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    train_loader, val_loader = build_dataloaders(args)
    total_steps_per_epoch = max(len(train_loader), 1)
    total_steps = args.num_epochs * total_steps_per_epoch

    amp_enabled = device.type == "cuda" and args.mixed_precision in {"fp16", "bf16"}
    amp_dtype = torch.float16 if args.mixed_precision == "fp16" else torch.bfloat16

    best_f1 = -1.0
    best_epoch = -1
    best_metrics = {}
    epochs_without_improve = 0
    global_step = 0

    config_dump = {k: v for k, v in vars(args).items()}
    config_dump["resolved_device"] = str(device)
    config_dump["resolved_pos_weight"] = float(pos_weight)
    _write_json(out_root / "config.json", config_dump)
    (out_root / "config.yaml").write_text(yaml.safe_dump(config_dump, sort_keys=True), encoding="utf-8")

    log_path = logs_dir / "train_log.jsonl"

    for epoch in range(1, args.num_epochs + 1):
        train_metrics = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            threshold=args.threshold,
            optimizer=optimizer,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            grad_clip=args.grad_clip,
        )

        val_metrics = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            threshold=args.threshold,
            optimizer=None,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            grad_clip=args.grad_clip,
        )

        global_step += total_steps_per_epoch
        if args.max_train_steps is not None and global_step > args.max_train_steps:
            break

        row = {
            "epoch": epoch,
            "global_step": global_step,
            "train": train_metrics,
            "val": val_metrics,
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        if epoch % args.save_every == 0:
            ckpt_path = ckpt_dir / f"epoch_{epoch:03d}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "args": vars(args),
                    "val_metrics": val_metrics,
                },
                ckpt_path,
            )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_epoch = epoch
            best_metrics = dict(val_metrics)
            epochs_without_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "best_metrics": best_metrics,
                },
                final_dir / "model.pt",
            )
            _write_json(final_dir / "best_metrics.json", {"epoch": epoch, **best_metrics})
        else:
            epochs_without_improve += 1

        if args.patience > 0 and epochs_without_improve >= args.patience:
            break

    summary = {
        "best_epoch": best_epoch,
        "best_f1": best_f1,
        "best_metrics": best_metrics,
        "num_epochs": args.num_epochs,
        "total_steps": total_steps,
    }
    _write_json(out_root / "summary.json", summary)


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
