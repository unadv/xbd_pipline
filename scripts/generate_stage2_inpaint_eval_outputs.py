import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml
from diffusers import StableDiffusionInpaintPipeline, UNet2DConditionModel
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl


def str2bool(v):
    if isinstance(v, bool):
        return v
    x = str(v).lower()
    if x in {"1", "true", "yes", "y"}:
        return True
    if x in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid bool: {v}")


def _dtype(device: str, precision: str):
    if device != "cuda":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    return torch.float32


def _resolve(path_str: str, project_root: Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (project_root / p).resolve()


def _to_project_relative(path: Path, project_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root.resolve()))
    except Exception:
        return str(path.resolve())


def _load_config(path: Optional[str]) -> Dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return data


def _merge_args(args, cfg: Dict):
    for key, value in cfg.items():
        if not hasattr(args, key):
            continue
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def _load_mask_binary(mask_path: Path, size: int) -> Image.Image:
    mask = Image.open(mask_path).convert("L").resize((size, size), Image.NEAREST)
    mask_np = np.asarray(mask)
    mask_bin_np = np.where(mask_np > 0, 255, 0).astype(np.uint8)
    return Image.fromarray(mask_bin_np, mode="L")


def _masked_input(init_image: Image.Image, mask_bin: Image.Image) -> Image.Image:
    rgb = np.asarray(init_image).copy()
    mask = np.asarray(mask_bin)
    rgb[mask > 0] = 0
    return Image.fromarray(rgb)


def _build_panel(
    condition: Image.Image,
    mask_bin: Image.Image,
    masked_input: Image.Image,
    generated: Image.Image,
    target: Image.Image,
) -> Image.Image:
    w, h = condition.size
    panel = Image.new("RGB", (w * 5, h))
    for i, img in enumerate([condition, mask_bin.convert("RGB"), masked_input, generated, target]):
        panel.paste(img.convert("RGB"), (w * i, 0))
    return panel


def _select_rows(
    rows: List[Dict],
    split: str,
    max_samples: int,
    seed: int,
    stratify_field: Optional[str] = None,
) -> List[Dict]:
    selected = [row for row in rows if split == "all" or row.get("split") == split]
    if max_samples and len(selected) > max_samples:
        rng = np.random.default_rng(seed)
        if stratify_field:
            groups: Dict[str, List[Dict]] = {}
            for row in selected:
                groups.setdefault(str(row.get(stratify_field, "")), []).append(row)
            if len(groups) > 1:
                per_group = max(1, max_samples // len(groups))
                remainder = max(0, max_samples - per_group * len(groups))
                out: List[Dict] = []
                for _, group_rows in sorted(groups.items()):
                    n = min(len(group_rows), per_group + (1 if remainder > 0 else 0))
                    remainder = max(0, remainder - 1)
                    idx = rng.choice(len(group_rows), size=n, replace=False)
                    out.extend(group_rows[i] for i in sorted(idx))
                if len(out) < max_samples:
                    used = {id(row) for row in out}
                    rest = [row for row in selected if id(row) not in used]
                    add_n = min(len(rest), max_samples - len(out))
                    if add_n > 0:
                        idx = rng.choice(len(rest), size=add_n, replace=False)
                        out.extend(rest[i] for i in sorted(idx))
                selected = out[:max_samples]
            else:
                idx = rng.choice(len(selected), size=max_samples, replace=False)
                selected = [selected[i] for i in sorted(idx)]
        else:
            idx = rng.choice(len(selected), size=max_samples, replace=False)
            selected = [selected[i] for i in sorted(idx)]
    return selected


def parse_args():
    p = argparse.ArgumentParser(description="Generate fixed Stage2 inpainting outputs for evaluation")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--project_root", type=str, default=str(ROOT))
    p.add_argument("--base_model", type=str, default=None)
    p.add_argument("--stage2_full_unet_path", type=str, default=None)
    p.add_argument("--stage2_lora_path", type=str, default=None)
    p.add_argument("--data_root", type=str, default=None)
    p.add_argument("--metadata_path", type=str, default=None)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--split", type=str, default=None)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--num_inference_steps", type=int, default=None)
    p.add_argument("--guidance_scale", type=float, default=None)
    p.add_argument("--strength", type=float, default=None)
    p.add_argument("--resolution", type=int, default=None)
    p.add_argument("--mixed_precision", type=str, default=None, choices=["fp16", "bf16", "fp32"])
    p.add_argument("--prompt", type=str, default=None)
    p.add_argument("--stratify_field", type=str, default=None)
    p.add_argument("--overwrite", type=str2bool, default=None)
    args = p.parse_args()
    return _merge_args(args, _load_config(args.config))


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    base_model = _resolve(args.base_model, project_root)
    data_root = _resolve(args.data_root, project_root)
    metadata_path = _resolve(args.metadata_path, project_root)
    output_dir = _resolve(args.output_dir, project_root)

    split = args.split or "val"
    max_samples = int(args.max_samples or 8)
    seed = int(args.seed if args.seed is not None else 42)
    resolution = int(args.resolution or 512)
    precision = args.mixed_precision or "fp16"
    prompt_default = args.prompt or "satellite image of buildings"
    overwrite = bool(args.overwrite)

    output_dir.mkdir(parents=True, exist_ok=True)
    gen_dir = output_dir / "generated"
    panel_dir = output_dir / "panels"
    gen_dir.mkdir(parents=True, exist_ok=True)
    panel_dir.mkdir(parents=True, exist_ok=True)

    rows = _select_rows(
        read_jsonl(str(metadata_path)),
        split=split,
        max_samples=max_samples,
        seed=seed,
        stratify_field=args.stratify_field,
    )
    if not rows:
        raise SystemExit(f"no metadata rows selected from {metadata_path} split={split}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = _dtype(device, precision)
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        str(base_model),
        torch_dtype=dtype,
        safety_checker=None,
    )
    if args.stage2_full_unet_path:
        unet_path = _resolve(args.stage2_full_unet_path, project_root)
        state_path = unet_path / "pytorch_model.bin" if unet_path.is_dir() else unet_path
        if state_path.is_file() and state_path.name == "pytorch_model.bin":
            unet = UNet2DConditionModel.from_pretrained(str(base_model), subfolder="unet", torch_dtype=dtype)
            state = torch.load(str(state_path), map_location="cpu")
            missing, unexpected = unet.load_state_dict(state, strict=True)
            if missing or unexpected:
                raise RuntimeError(f"UNet state dict mismatch: missing={missing[:10]} unexpected={unexpected[:10]}")
            pipe.unet = unet
        else:
            pipe.unet = UNet2DConditionModel.from_pretrained(str(unet_path), torch_dtype=dtype)
    if args.stage2_lora_path:
        lora_path = _resolve(args.stage2_lora_path, project_root)
        if lora_path.is_file():
            pipe.load_lora_weights(str(lora_path.parent), weight_name=lora_path.name)
        else:
            pipe.load_lora_weights(str(lora_path))
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    out_rows: List[Dict] = []
    for i, row in enumerate(rows):
        image_id = str(row.get("image_id") or Path(row["target_image"]).stem)
        condition_path = data_root / row["condition_image"]
        target_path = data_root / row["target_image"]
        mask_path = data_root / row["mask"]

        out_image = gen_dir / f"{image_id}_seed{seed + i}.png"
        out_panel = panel_dir / f"{image_id}_seed{seed + i}_panel.png"
        prompt = row["prompt"] if "prompt" in row else prompt_default
        if out_image.exists() and out_panel.exists() and not overwrite:
            out_rows.append(
                {
                    "sample_id": image_id,
                    "seed": seed + i,
                    "condition_image": _to_project_relative(condition_path, project_root),
                    "target_image": _to_project_relative(target_path, project_root),
                    "mask": _to_project_relative(mask_path, project_root),
                    "generated_image": _to_project_relative(out_image, project_root),
                    "panel": _to_project_relative(out_panel, project_root),
                    "prompt": prompt,
                    "split": row.get("split"),
                    "damage_level": row.get("damage_level"),
                    "event_id": row.get("event_id"),
                    "xbd_split": row.get("xbd_split"),
                }
            )
            continue

        condition = Image.open(condition_path).convert("RGB").resize((resolution, resolution), Image.LANCZOS)
        target = Image.open(target_path).convert("RGB").resize((resolution, resolution), Image.LANCZOS)
        mask_bin = _load_mask_binary(mask_path, resolution)
        masked = _masked_input(condition, mask_bin)
        generator = torch.Generator(device=device).manual_seed(seed + i)
        raw = pipe(
            prompt=str(prompt),
            image=masked,
            mask_image=mask_bin,
            guidance_scale=float(args.guidance_scale if args.guidance_scale is not None else 7.5),
            num_inference_steps=int(args.num_inference_steps if args.num_inference_steps is not None else 30),
            strength=float(args.strength if args.strength is not None else 1.0),
            generator=generator,
        ).images[0]
        generated = Image.composite(raw, condition, mask_bin)
        generated.save(out_image)
        _build_panel(condition, mask_bin, masked, generated, target).save(out_panel)
        out_rows.append(
            {
                "sample_id": image_id,
                "seed": seed + i,
                "condition_image": _to_project_relative(condition_path, project_root),
                "target_image": _to_project_relative(target_path, project_root),
                "mask": _to_project_relative(mask_path, project_root),
                "generated_image": _to_project_relative(out_image, project_root),
                "panel": _to_project_relative(out_panel, project_root),
                "prompt": prompt,
                "split": row.get("split"),
                "damage_level": row.get("damage_level"),
                "event_id": row.get("event_id"),
                "xbd_split": row.get("xbd_split"),
                "mask_pixels": row.get("mask_pixels"),
            }
        )

    index_path = output_dir / "eval_index.jsonl"
    write_jsonl(str(index_path), out_rows)
    summary = {
        "rows": len(out_rows),
        "index": _to_project_relative(index_path, project_root),
        "output_dir": _to_project_relative(output_dir, project_root),
        "resolution": resolution,
        "base_model": _to_project_relative(base_model, project_root),
        "stage2_full_unet_path": args.stage2_full_unet_path,
        "stage2_lora_path": args.stage2_lora_path,
        "stratify_field": args.stratify_field,
    }
    (output_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
