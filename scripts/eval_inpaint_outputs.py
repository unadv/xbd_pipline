import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from PIL import Image
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl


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
        if hasattr(args, key) and getattr(args, key) is None:
            setattr(args, key, value)
    return args


def _image_to_float_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _mask_to_bool(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8) > 0


def _resize_rgb(img: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    h, w = hw
    pil = Image.fromarray(np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8), mode="RGB")
    pil = pil.resize((w, h), Image.LANCZOS)
    return np.asarray(pil, dtype=np.float32) / 255.0


def _resize_mask(mask01: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    h, w = hw
    pil = Image.fromarray(mask01.astype(np.uint8) * 255, mode="L").resize((w, h), Image.NEAREST)
    return np.asarray(pil, dtype=np.uint8) > 0


def _align(generated: np.ndarray, target: np.ndarray, condition: np.ndarray, mask01: np.ndarray):
    hw = (generated.shape[0], generated.shape[1])
    resized = False
    if target.shape[:2] != hw:
        target = _resize_rgb(target, hw)
        resized = True
    if condition.shape[:2] != hw:
        condition = _resize_rgb(condition, hw)
        resized = True
    if mask01.shape != hw:
        mask01 = _resize_mask(mask01, hw)
        resized = True
    return target, condition, mask01, resized


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    min_hw = min(a.shape[0], a.shape[1])
    if min_hw < 3:
        return float("nan")
    win_size = min(7, min_hw if min_hw % 2 == 1 else min_hw - 1)
    if win_size < 3:
        return float("nan")
    return float(structural_similarity(a, b, data_range=1.0, channel_axis=2, win_size=win_size))


def _masked_l1(a: np.ndarray, b: np.ndarray, mask01: np.ndarray) -> float:
    denom = float(mask01.sum()) * float(a.shape[2])
    if denom <= 0:
        return float("nan")
    return float((np.abs(a - b) * mask01[..., None]).sum() / denom)


def _masked_psnr(a: np.ndarray, b: np.ndarray, mask01: np.ndarray) -> float:
    denom = float(mask01.sum()) * float(a.shape[2])
    if denom <= 0:
        return float("nan")
    mse = float((((a - b) ** 2) * mask01[..., None]).sum() / denom)
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def _masked_ssim(a: np.ndarray, b: np.ndarray, mask01: np.ndarray) -> float:
    ys, xs = np.where(mask01)
    if ys.size < 9:
        return float("nan")
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    ca = a[y1:y2, x1:x2].copy()
    cb = b[y1:y2, x1:x2].copy()
    cm = mask01[y1:y2, x1:x2]
    ca[~cm] = 0.0
    cb[~cm] = 0.0
    return _ssim(ca, cb)


def _bbox_crop(
    img: np.ndarray,
    mask01: np.ndarray,
    pad: int,
    min_size: int,
) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[int, int, int, int]]]:
    ys, xs = np.where(mask01)
    if ys.size == 0:
        return img, mask01, None
    h, w = mask01.shape
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    cy = (y1 + y2) // 2
    cx = (x1 + x2) // 2
    bh = max(y2 - y1 + 2 * pad, min_size)
    bw = max(x2 - x1 + 2 * pad, min_size)
    y1 = max(0, cy - bh // 2)
    x1 = max(0, cx - bw // 2)
    y2 = min(h, y1 + bh)
    x2 = min(w, x1 + bw)
    y1 = max(0, y2 - bh)
    x1 = max(0, x2 - bw)
    return img[y1:y2, x1:x2], mask01[y1:y2, x1:x2], (y1, x1, y2, x2)


def _fixed_square_crop(
    img: np.ndarray,
    mask01: np.ndarray,
    crop_size: int,
) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[int, int, int, int]]]:
    ys, xs = np.where(mask01)
    if ys.size == 0:
        return img, mask01, None
    h, w = mask01.shape
    size = max(1, min(int(crop_size), h, w))
    cy = int(round(float(ys.mean())))
    cx = int(round(float(xs.mean())))
    y1 = max(0, min(h - size, cy - size // 2))
    x1 = max(0, min(w - size, cx - size // 2))
    y2 = y1 + size
    x2 = x1 + size
    return img[y1:y2, x1:x2], mask01[y1:y2, x1:x2], (y1, x1, y2, x2)


def _mask_crop(
    img: np.ndarray,
    mask01: np.ndarray,
    mode: str,
    pad: int,
    min_size: int,
    crop_size: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[int, int, int, int]]]:
    if mode == "bbox":
        return _bbox_crop(img, mask01, pad=pad, min_size=min_size)
    if mode == "fixed_square":
        if crop_size is None:
            crop_size = min_size
        return _fixed_square_crop(img, mask01, crop_size=crop_size)
    raise ValueError(f"unknown crop mode: {mode}")


def _mask_bbox(mask01: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask01)
    if ys.size == 0:
        return None
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1


def _mask_area_bucket(area_ratio: float, thresholds: Sequence[float]) -> str:
    if len(thresholds) != 2:
        raise ValueError("mask_area_thresholds must contain exactly two values")
    small, medium = sorted(float(x) for x in thresholds)
    if area_ratio < small:
        return "small"
    if area_ratio < medium:
        return "medium"
    return "large"


def _mean_std(values: Sequence[float]) -> Dict:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v)) and not math.isinf(float(v))]
    if not clean:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0,
        "n": len(clean),
    }


def _jsonable(value):
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


class LPIPSEvaluator:
    def __init__(self, device: str = "auto", net: str = "alex"):
        import torch
        import lpips

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.torch = torch
        self.model = lpips.LPIPS(net=net).to(self.device).eval()

    def _to_tensor(self, img: np.ndarray):
        x = self.torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float()
        x = x * 2.0 - 1.0
        return x.to(self.device)

    def distance(self, a: np.ndarray, b: np.ndarray, mask01: Optional[np.ndarray] = None) -> float:
        ta = self._to_tensor(a)
        tb = self._to_tensor(b)
        if mask01 is not None:
            tm = self.torch.from_numpy(mask01.astype(np.float32))[None, None, ...].to(self.device)
            ta = ta * tm
            tb = tb * tm
        with self.torch.no_grad():
            out = self.model(ta, tb).reshape(-1)[0]
        return float(out.detach().cpu().item())


class FIDKIDEvaluator:
    def __init__(self, subset_size: int = 10, device: str = "auto"):
        import torch
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.torch = torch
        self.fid = FrechetInceptionDistance(feature=2048, normalize=False).to(self.device)
        self.kid = KernelInceptionDistance(subset_size=max(2, int(subset_size)), normalize=False).to(self.device)

    def _to_uint8_tensor(self, img: np.ndarray):
        x = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
        return self.torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def update(self, real_img: np.ndarray, fake_img: np.ndarray):
        self.fid.update(self._to_uint8_tensor(real_img), real=True)
        self.fid.update(self._to_uint8_tensor(fake_img), real=False)
        self.kid.update(self._to_uint8_tensor(real_img), real=True)
        self.kid.update(self._to_uint8_tensor(fake_img), real=False)

    def compute(self) -> Dict:
        kid_mean, kid_std = self.kid.compute()
        return {
            "fid": float(self.fid.compute().detach().cpu().item()),
            "kid_mean": float(kid_mean.detach().cpu().item()),
            "kid_std": float(kid_std.detach().cpu().item()),
        }


class CLIPCMMDCalculator:
    def __init__(
        self,
        model_name_or_path: str = "openai/clip-vit-base-patch32",
        device: str = "auto",
        batch_size: int = 16,
        sigmas: Optional[Sequence[float]] = None,
    ):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.torch = torch
        self.processor = CLIPProcessor.from_pretrained(model_name_or_path)
        self.model = CLIPModel.from_pretrained(model_name_or_path).to(self.device).eval()
        self.batch_size = max(1, int(batch_size))
        self.sigmas = [float(x) for x in (sigmas or [0.1, 0.2, 0.5, 1.0, 2.0, 5.0])]

    @staticmethod
    def _to_pil(img: np.ndarray) -> Image.Image:
        x = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(x, mode="RGB")

    def _embed(self, imgs: Sequence[np.ndarray]):
        if not imgs:
            raise ValueError("no images to embed")
        feats = []
        with self.torch.no_grad():
            for i in range(0, len(imgs), self.batch_size):
                batch = [self._to_pil(img) for img in imgs[i : i + self.batch_size]]
                inputs = self.processor(images=batch, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                emb = self.model.get_image_features(**inputs)
                emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                feats.append(emb.detach().cpu())
        return self.torch.cat(feats, dim=0)

    def compute(self, real_imgs: Sequence[np.ndarray], fake_imgs: Sequence[np.ndarray]) -> Dict:
        if len(real_imgs) != len(fake_imgs):
            raise ValueError("real/fake image counts differ")
        real = self._embed(real_imgs)
        fake = self._embed(fake_imgs)
        value = _mmd2_rbf(real.numpy(), fake.numpy(), self.sigmas)
        return {
            "cmmd": float(value),
            "num_real": len(real_imgs),
            "num_fake": len(fake_imgs),
            "clip_model": str(getattr(self.model.config, "_name_or_path", "")),
            "kernel": "multi_rbf_biased",
            "sigmas": self.sigmas,
        }


def _mmd2_rbf(x: np.ndarray, y: np.ndarray, sigmas: Sequence[float]) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("features must be 2D")
    if x.shape[1] != y.shape[1]:
        raise ValueError("feature dimensions differ")

    def sq_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        aa = np.sum(a * a, axis=1, keepdims=True)
        bb = np.sum(b * b, axis=1, keepdims=True).T
        return np.maximum(aa + bb - 2.0 * (a @ b.T), 0.0)

    dxx = sq_dist(x, x)
    dyy = sq_dist(y, y)
    dxy = sq_dist(x, y)
    kxx = np.zeros_like(dxx)
    kyy = np.zeros_like(dyy)
    kxy = np.zeros_like(dxy)
    for sigma in sigmas:
        gamma = 1.0 / (2.0 * float(sigma) ** 2)
        kxx += np.exp(-gamma * dxx)
        kyy += np.exp(-gamma * dyy)
        kxy += np.exp(-gamma * dxy)
    kxx /= float(len(sigmas))
    kyy /= float(len(sigmas))
    kxy /= float(len(sigmas))
    return max(float(kxx.mean() + kyy.mean() - 2.0 * kxy.mean()), 0.0)


def _parse_float_list(text: Optional[str]) -> Optional[List[float]]:
    if text is None:
        return None
    out = []
    for token in str(text).split(","):
        token = token.strip()
        if token:
            out.append(float(token))
    return out or None


def _parse_float_thresholds(value) -> List[float]:
    if value is None:
        return [0.005, 0.02]
    if isinstance(value, (list, tuple)):
        out = [float(x) for x in value]
    else:
        parsed = _parse_float_list(str(value))
        out = parsed or []
    if len(out) != 2:
        raise ValueError("mask_area_thresholds must provide two comma-separated values")
    return out


def _summarize_grouped(grouped_vals: Dict[str, Dict[str, List[float]]]) -> Dict:
    return {
        group: {key: _mean_std(values) for key, values in sorted(metric_vals.items())}
        for group, metric_vals in sorted(grouped_vals.items())
    }


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate generic inpainting outputs")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--project_root", type=str, default=str(ROOT))
    p.add_argument("--eval_index", type=str, default=None)
    p.add_argument("--output_json", type=str, default=None)
    p.add_argument("--crop_pad", type=int, default=None)
    p.add_argument("--crop_min_size", type=int, default=None)
    p.add_argument("--crop_mode", type=str, default=None, choices=["bbox", "fixed_square"])
    p.add_argument("--crop_size", type=int, default=None)
    p.add_argument("--mask_area_thresholds", type=str, default=None)
    p.add_argument("--compute_lpips", action="store_true", default=None)
    p.add_argument("--compute_fid_kid", action="store_true", default=None)
    p.add_argument("--compute_cmmd", action="store_true", default=None)
    p.add_argument("--include_rows", action="store_true", default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--lpips_net", type=str, default=None, choices=["alex", "vgg", "squeeze"])
    p.add_argument("--clip_model_name_or_path", type=str, default=None)
    p.add_argument("--clip_batch_size", type=int, default=None)
    p.add_argument("--cmmd_sigmas", type=str, default=None)
    args = p.parse_args()
    return _merge_args(args, _load_config(args.config))


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    eval_index = _resolve(args.eval_index, project_root)
    output_json = _resolve(args.output_json, project_root)
    crop_pad = int(args.crop_pad if args.crop_pad is not None else 64)
    crop_min_size = int(args.crop_min_size if args.crop_min_size is not None else 128)
    crop_mode = args.crop_mode or "bbox"
    crop_size = int(args.crop_size) if args.crop_size is not None else None
    mask_area_thresholds = _parse_float_thresholds(args.mask_area_thresholds)
    device = args.device or "auto"
    lpips_net = args.lpips_net or "alex"
    clip_model_name_or_path = args.clip_model_name_or_path or "openai/clip-vit-base-patch32"
    clip_batch_size = int(args.clip_batch_size if args.clip_batch_size is not None else 16)
    cmmd_sigmas = _parse_float_list(args.cmmd_sigmas)

    rows = read_jsonl(str(eval_index))
    if not rows:
        raise SystemExit(f"empty eval index: {eval_index}")

    lpips_eval = None
    lpips_status = {"status": "disabled"}
    if args.compute_lpips:
        try:
            lpips_eval = LPIPSEvaluator(device=device, net=lpips_net)
            lpips_status = {"status": "ok", "net": lpips_net}
        except Exception as exc:
            lpips_status = {"status": "not_available", "reason": str(exc)}

    global_fid = crop_fid = condition_global_fid = condition_crop_fid = None
    fid_status = {"status": "disabled"}
    if args.compute_fid_kid:
        try:
            subset = max(2, min(100, len(rows)))
            global_fid = FIDKIDEvaluator(subset_size=subset, device=device)
            crop_fid = FIDKIDEvaluator(subset_size=subset, device=device)
            condition_global_fid = FIDKIDEvaluator(subset_size=subset, device=device)
            condition_crop_fid = FIDKIDEvaluator(subset_size=subset, device=device)
            fid_status = {"status": "ok", "subset_size": subset}
        except Exception as exc:
            fid_status = {"status": "not_available", "reason": str(exc)}

    cmmd_eval = None
    cmmd_status = {"status": "disabled"}
    if args.compute_cmmd:
        try:
            cmmd_eval = CLIPCMMDCalculator(
                model_name_or_path=clip_model_name_or_path,
                device=device,
                batch_size=clip_batch_size,
                sigmas=cmmd_sigmas,
            )
            cmmd_status = {
                "status": "ok",
                "clip_model_name_or_path": clip_model_name_or_path,
                "batch_size": clip_batch_size,
                "sigmas": cmmd_eval.sigmas,
            }
        except Exception as exc:
            cmmd_status = {"status": "not_available", "reason": str(exc)}

    vals: Dict[str, List[float]] = defaultdict(list)
    by_damage: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    by_mask_area: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    row_payload: List[Dict] = []
    resized_count = 0
    cmmd_global_real: List[np.ndarray] = []
    cmmd_global_fake: List[np.ndarray] = []
    cmmd_crop_real: List[np.ndarray] = []
    cmmd_crop_fake: List[np.ndarray] = []
    cmmd_condition_global_fake: List[np.ndarray] = []
    cmmd_condition_crop_fake: List[np.ndarray] = []

    for row in rows:
        gen = _image_to_float_rgb(_resolve(row["generated_image"], project_root))
        target = _image_to_float_rgb(_resolve(row["target_image"], project_root))
        condition = _image_to_float_rgb(_resolve(row["condition_image"], project_root))
        mask01 = _mask_to_bool(_resolve(row["mask"], project_root))
        target, condition, mask01, resized = _align(gen, target, condition, mask01)
        resized_count += int(resized)

        gen_crop, crop_mask, crop_bbox = _mask_crop(
            gen, mask01, mode=crop_mode, pad=crop_pad, min_size=crop_min_size, crop_size=crop_size
        )
        target_crop, _, _ = _mask_crop(
            target, mask01, mode=crop_mode, pad=crop_pad, min_size=crop_min_size, crop_size=crop_size
        )
        condition_crop, _, _ = _mask_crop(
            condition, mask01, mode=crop_mode, pad=crop_pad, min_size=crop_min_size, crop_size=crop_size
        )
        outside = ~mask01
        mask_pixels = int(mask01.sum())
        mask_area_ratio = float(mask_pixels / float(mask01.size))
        mask_area_bucket = _mask_area_bucket(mask_area_ratio, mask_area_thresholds)

        metrics = {
            "global_psnr": _psnr(gen, target),
            "global_ssim": _ssim(gen, target),
            "mask_l1": _masked_l1(gen, target, mask01),
            "mask_psnr": _masked_psnr(gen, target, mask01),
            "mask_ssim": _masked_ssim(gen, target, mask01),
            "crop_psnr": _psnr(gen_crop, target_crop),
            "crop_ssim": _ssim(gen_crop, target_crop),
            "outside_l1": _masked_l1(gen, condition, outside),
            "outside_ssim": _masked_ssim(gen, condition, outside),
            "condition_mask_l1": _masked_l1(condition, target, mask01),
            "condition_mask_psnr": _masked_psnr(condition, target, mask01),
            "condition_crop_psnr": _psnr(condition_crop, target_crop),
            "condition_crop_ssim": _ssim(condition_crop, target_crop),
        }
        if lpips_eval is not None:
            metrics["global_lpips"] = lpips_eval.distance(gen, target)
            metrics["mask_lpips"] = lpips_eval.distance(gen, target, mask01=mask01)
            metrics["crop_lpips"] = lpips_eval.distance(gen_crop, target_crop)
            metrics["condition_crop_lpips"] = lpips_eval.distance(condition_crop, target_crop)

        for key, value in metrics.items():
            vals[key].append(value)
            by_damage[str(row.get("damage_level") or "unknown")][key].append(value)
            by_mask_area[mask_area_bucket][key].append(value)

        if (
            global_fid is not None
            and crop_fid is not None
            and condition_global_fid is not None
            and condition_crop_fid is not None
        ):
            global_fid.update(real_img=target, fake_img=gen)
            crop_fid.update(real_img=target_crop, fake_img=gen_crop)
            condition_global_fid.update(real_img=target, fake_img=condition)
            condition_crop_fid.update(real_img=target_crop, fake_img=condition_crop)
        if cmmd_eval is not None:
            cmmd_global_real.append(target)
            cmmd_global_fake.append(gen)
            cmmd_crop_real.append(target_crop)
            cmmd_crop_fake.append(gen_crop)
            cmmd_condition_global_fake.append(condition)
            cmmd_condition_crop_fake.append(condition_crop)

        if args.include_rows:
            row_payload.append(
                {
                    "sample_id": row.get("sample_id"),
                    "generated_image": row.get("generated_image"),
                    "target_image": row.get("target_image"),
                    "mask": row.get("mask"),
                    "panel": row.get("panel"),
                    "damage_level": row.get("damage_level"),
                    "event_id": row.get("event_id"),
                    "xbd_split": row.get("xbd_split"),
                    "seed": row.get("seed"),
                    "prompt": row.get("prompt"),
                    "mask_pixels": mask_pixels,
                    "mask_area_ratio": mask_area_ratio,
                    "mask_area_bucket": mask_area_bucket,
                    "mask_bbox": _mask_bbox(mask01),
                    "crop_bbox": crop_bbox,
                    "metrics": {k: _jsonable(v) for k, v in metrics.items()},
                }
            )

    summary = {key: _mean_std(values) for key, values in sorted(vals.items())}
    dist = {
        "global": {"status": "disabled"},
        "crop": {"status": "disabled"},
        "cmmd_global": {"status": "disabled"},
        "cmmd_crop": {"status": "disabled"},
        "condition_global": {"status": "disabled"},
        "condition_crop": {"status": "disabled"},
        "cmmd_condition_global": {"status": "disabled"},
        "cmmd_condition_crop": {"status": "disabled"},
    }
    if (
        global_fid is not None
        and crop_fid is not None
        and condition_global_fid is not None
        and condition_crop_fid is not None
    ):
        try:
            dist["global"] = {"status": "ok", **global_fid.compute()}
            dist["crop"] = {"status": "ok", **crop_fid.compute()}
            dist["condition_global"] = {"status": "ok", **condition_global_fid.compute()}
            dist["condition_crop"] = {"status": "ok", **condition_crop_fid.compute()}
        except Exception as exc:
            dist["global"] = {"status": "error", "reason": str(exc)}
            dist["crop"] = {"status": "error", "reason": str(exc)}
            dist["condition_global"] = {"status": "error", "reason": str(exc)}
            dist["condition_crop"] = {"status": "error", "reason": str(exc)}
    if cmmd_eval is not None:
        try:
            dist["cmmd_global"] = {"status": "ok", **cmmd_eval.compute(cmmd_global_real, cmmd_global_fake)}
            dist["cmmd_crop"] = {"status": "ok", **cmmd_eval.compute(cmmd_crop_real, cmmd_crop_fake)}
            dist["cmmd_condition_global"] = {
                "status": "ok",
                **cmmd_eval.compute(cmmd_global_real, cmmd_condition_global_fake),
            }
            dist["cmmd_condition_crop"] = {
                "status": "ok",
                **cmmd_eval.compute(cmmd_crop_real, cmmd_condition_crop_fake),
            }
        except Exception as exc:
            dist["cmmd_global"] = {"status": "error", "reason": str(exc)}
            dist["cmmd_crop"] = {"status": "error", "reason": str(exc)}
            dist["cmmd_condition_global"] = {"status": "error", "reason": str(exc)}
            dist["cmmd_condition_crop"] = {"status": "error", "reason": str(exc)}

    payload = {
        "config": {
            "eval_index": _to_project_relative(eval_index, project_root),
            "crop_pad": crop_pad,
            "crop_min_size": crop_min_size,
            "crop_mode": crop_mode,
            "crop_size": crop_size,
            "mask_area_thresholds": mask_area_thresholds,
            "compute_lpips": bool(args.compute_lpips),
            "compute_fid_kid": bool(args.compute_fid_kid),
            "compute_cmmd": bool(args.compute_cmmd),
            "clip_model_name_or_path": clip_model_name_or_path,
            "clip_batch_size": clip_batch_size,
            "cmmd_sigmas": cmmd_sigmas,
            "device": device,
        },
        "counts": {"rows": len(rows), "resized_rows": resized_count},
        "optional_dependencies": {"lpips": lpips_status, "fid_kid": fid_status, "cmmd": cmmd_status},
        "summary": summary,
        "summary_by_damage_level": _summarize_grouped(by_damage),
        "summary_by_mask_area_bucket": _summarize_grouped(by_mask_area),
        "distribution_metrics": dist,
    }
    if args.include_rows:
        payload["rows"] = row_payload

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"inpaint metrics saved: {output_json}")
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
    print(json.dumps(payload["distribution_metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
