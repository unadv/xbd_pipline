import argparse
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl


def _parse_int_list(text: str) -> List[int]:
    out: List[int] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        out.append(int(token))
    return sorted(set(out))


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


def _align_to_reference(
    ref: np.ndarray,
    real: np.ndarray,
    pre: np.ndarray,
    mask01: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    ref_hw = (ref.shape[0], ref.shape[1])
    resized = False

    if (real.shape[0], real.shape[1]) != ref_hw:
        real = _resize_rgb(real, ref_hw)
        resized = True
    if (pre.shape[0], pre.shape[1]) != ref_hw:
        pre = _resize_rgb(pre, ref_hw)
        resized = True
    if (mask01.shape[0], mask01.shape[1]) != ref_hw:
        mask01 = _resize_mask(mask01, ref_hw)
        resized = True

    return real, pre, mask01, resized


def _masked_l1(a: np.ndarray, b: np.ndarray, mask01: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError("shape mismatch")
    m = mask01.astype(np.float32)
    denom = float(m.sum()) * float(a.shape[2])
    if denom <= 0:
        return float("nan")
    return float((np.abs(a - b) * m[..., None]).sum() / denom)


def _masked_psnr(a: np.ndarray, b: np.ndarray, mask01: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError("shape mismatch")
    m = mask01.astype(np.float32)
    denom = float(m.sum()) * float(a.shape[2])
    if denom <= 0:
        return float("nan")
    mse = float((((a - b) ** 2) * m[..., None]).sum() / denom)
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def _masked_ssim(a: np.ndarray, b: np.ndarray, mask01: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError("shape mismatch")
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

    min_hw = min(ca.shape[0], ca.shape[1])
    if min_hw < 3:
        return float("nan")
    win_size = min(7, min_hw if min_hw % 2 == 1 else min_hw - 1)
    if win_size < 3:
        return float("nan")

    return float(
        structural_similarity(
            ca,
            cb,
            data_range=1.0,
            channel_axis=2,
            win_size=win_size,
        )
    )


def _mean_std(values: Sequence[float]) -> Tuple[Optional[float], Optional[float], int]:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not clean:
        return None, None, 0
    mean_v = float(np.mean(clean))
    std_v = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    return mean_v, std_v, len(clean)


@dataclass
class PairItem:
    sample_id: str
    synth_seed: int
    synth_path: Path
    real_post_path: Path
    pre_path: Path
    mask_path: Path
    stage2_route: str


class LPIPSEvaluator:
    def __init__(self, device: str = "auto", net: str = "alex"):
        import torch  # local import to keep script usable without torch at import time
        import lpips

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.torch = torch
        self.model = lpips.LPIPS(net=net).to(self.device).eval()

    def _to_tensor(self, img: np.ndarray) -> "torch.Tensor":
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
    def __init__(self, subset_size: int = 100, device: str = "auto"):
        import torch
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.torch = torch
        self.fid = FrechetInceptionDistance(feature=2048, normalize=False).to(self.device)
        self.kid = KernelInceptionDistance(subset_size=max(10, int(subset_size)), normalize=False).to(self.device)

    def _to_uint8_tensor(self, img: np.ndarray) -> "torch.Tensor":
        x = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
        t = self.torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
        return t.to(self.device)

    def update(self, real_img: np.ndarray, fake_img: np.ndarray):
        real_t = self._to_uint8_tensor(real_img)
        fake_t = self._to_uint8_tensor(fake_img)
        self.fid.update(real_t, real=True)
        self.fid.update(fake_t, real=False)
        self.kid.update(real_t, real=True)
        self.kid.update(fake_t, real=False)

    def compute(self) -> Dict[str, float]:
        fid_val = float(self.fid.compute().detach().cpu().item())
        kid_mean, kid_std = self.kid.compute()
        return {
            "fid": fid_val,
            "kid_mean": float(kid_mean.detach().cpu().item()),
            "kid_std": float(kid_std.detach().cpu().item()),
        }


def _load_stage2_meta_map(stage2_train_metadata: Path, stage2_train_root: Path) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    rows = read_jsonl(str(stage2_train_metadata))
    for row in rows:
        sid = Path(row["target_image"]).stem
        out[sid] = {
            "sample_id": sid,
            "real_post_path": (stage2_train_root / row["target_image"]).resolve(),
            "pre_path": (stage2_train_root / row["condition_image"]).resolve(),
            "mask_path": (stage2_train_root / row["mask"]).resolve(),
        }
    return out


def _collect_pairs(
    synthetic_index: Path,
    project_root: Path,
    stage2_meta_map: Dict[str, Dict],
    stage2_route: str,
    synth_seeds: Optional[Sequence[int]],
    max_samples: Optional[int],
    sample_seed: int,
) -> Tuple[List[PairItem], Dict]:
    rows = read_jsonl(str(synthetic_index))
    seen = set()
    items: List[PairItem] = []
    counters = {
        "rows_total": len(rows),
        "rows_filtered": 0,
        "rows_missing_metadata": 0,
        "rows_missing_files": 0,
        "rows_deduped": 0,
    }

    seeds_set = set(synth_seeds) if synth_seeds else None

    for row in rows:
        if row.get("source_type") != "synthetic":
            continue
        if row.get("split") != "train":
            continue
        if row.get("stage2_route") != stage2_route:
            continue

        synth_seed = int(row.get("synth_seed"))
        if seeds_set is not None and synth_seed not in seeds_set:
            continue

        sid = str(row["sample_id"])
        key = (sid, synth_seed, str(row["post_image"]))
        if key in seen:
            counters["rows_deduped"] += 1
            continue
        seen.add(key)

        meta = stage2_meta_map.get(sid)
        if meta is None:
            counters["rows_missing_metadata"] += 1
            continue

        synth_path = _resolve(str(row["post_image"]), project_root)
        real_post = meta["real_post_path"]
        pre_path = meta["pre_path"]
        mask_path = meta["mask_path"]

        if not synth_path.exists() or not real_post.exists() or not pre_path.exists() or not mask_path.exists():
            counters["rows_missing_files"] += 1
            continue

        items.append(
            PairItem(
                sample_id=sid,
                synth_seed=synth_seed,
                synth_path=synth_path,
                real_post_path=real_post,
                pre_path=pre_path,
                mask_path=mask_path,
                stage2_route=stage2_route,
            )
        )
        counters["rows_filtered"] += 1

    if max_samples is not None and max_samples > 0 and len(items) > max_samples:
        rng = random.Random(sample_seed)
        items = rng.sample(items, max_samples)

    return items, counters


def _compute_diversity_lpips(
    pairs: Sequence[PairItem],
    lpips_eval: Optional[LPIPSEvaluator],
) -> Dict:
    if lpips_eval is None:
        return {
            "status": "not_available",
            "reason": "lpips package unavailable",
        }

    by_sample: Dict[str, List[PairItem]] = defaultdict(list)
    for item in pairs:
        by_sample[item.sample_id].append(item)

    pair_scores: List[float] = []
    sample_scores: Dict[str, float] = {}

    for sample_id, items in by_sample.items():
        if len(items) < 2:
            continue
        items = sorted(items, key=lambda x: x.synth_seed)
        per_sample: List[float] = []

        base_mask = _mask_to_bool(items[0].mask_path)
        cache: Dict[int, np.ndarray] = {}
        for it in items:
            cache[it.synth_seed] = _image_to_float_rgb(it.synth_path)

        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a = cache[items[i].synth_seed]
                b = cache[items[j].synth_seed]
                ref_hw = (a.shape[0], a.shape[1])
                if (b.shape[0], b.shape[1]) != ref_hw:
                    b = _resize_rgb(b, ref_hw)
                mask = base_mask
                if (mask.shape[0], mask.shape[1]) != ref_hw:
                    mask = _resize_mask(mask, ref_hw)
                score = lpips_eval.distance(a, b, mask01=mask)
                per_sample.append(score)
                pair_scores.append(score)

        if per_sample:
            sample_scores[sample_id] = float(np.mean(per_sample))

    mean_v, std_v, n = _mean_std(pair_scores)
    return {
        "status": "ok",
        "pair_count": n,
        "sample_count": len(sample_scores),
        "lpips_diversity_mean": mean_v,
        "lpips_diversity_std": std_v,
    }


def _to_jsonable(value):
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Stage2 synthetic image quality metrics")
    p.add_argument("--synthetic_index", type=str, default="data_store/full/stage3/synthetic/synthetic_index.jsonl")
    p.add_argument("--stage2_train_metadata", type=str, default="data_store/full/stage2/train/metadata.jsonl")
    p.add_argument("--stage2_train_root", type=str, default="data_store/full/stage2/train")
    p.add_argument("--project_root", type=str, default=str(ROOT))

    p.add_argument("--stage2_route", type=str, default="stage1_full->full")
    p.add_argument("--synth_seeds", type=str, default="")
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--sample_seed", type=int, default=2026)

    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--lpips_net", type=str, default="alex", choices=["alex", "vgg", "squeeze"])
    p.add_argument("--compute_lpips", action="store_true")
    p.add_argument("--compute_fid_kid", action="store_true")
    p.add_argument("--compute_diversity_lpips", action="store_true")
    p.add_argument("--strict_optional", action="store_true")

    p.add_argument("--include_rows", action="store_true")
    p.add_argument("--output_json", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    synthetic_index = Path(args.synthetic_index).resolve()
    stage2_train_metadata = Path(args.stage2_train_metadata).resolve()
    stage2_train_root = Path(args.stage2_train_root).resolve()

    synth_seeds = _parse_int_list(args.synth_seeds) if args.synth_seeds.strip() else None
    stage2_meta_map = _load_stage2_meta_map(stage2_train_metadata, stage2_train_root)

    pairs, counters = _collect_pairs(
        synthetic_index=synthetic_index,
        project_root=project_root,
        stage2_meta_map=stage2_meta_map,
        stage2_route=args.stage2_route,
        synth_seeds=synth_seeds,
        max_samples=args.max_samples,
        sample_seed=args.sample_seed,
    )

    if not pairs:
        raise SystemExit("no valid synthetic rows found after filtering")

    lpips_eval = None
    lpips_status = {"status": "disabled"}
    if args.compute_lpips or args.compute_diversity_lpips:
        try:
            lpips_eval = LPIPSEvaluator(device=args.device, net=args.lpips_net)
            lpips_status = {"status": "ok"}
        except Exception as exc:
            lpips_status = {"status": "not_available", "reason": str(exc)}
            if args.strict_optional:
                raise

    fidkid_eval = None
    fidkid_status = {"status": "disabled"}
    if args.compute_fid_kid:
        subset_size = min(100, max(10, len(pairs) // 10))
        try:
            fidkid_eval = FIDKIDEvaluator(subset_size=subset_size, device=args.device)
            fidkid_status = {"status": "ok", "subset_size": subset_size}
        except Exception as exc:
            fidkid_status = {"status": "not_available", "reason": str(exc)}
            if args.strict_optional:
                raise

    masked_psnr_vals: List[float] = []
    masked_ssim_vals: List[float] = []
    masked_lpips_vals: List[float] = []
    outside_l1_vals: List[float] = []
    outside_ssim_vals: List[float] = []

    resized_count = 0
    per_row: List[Dict] = []

    for item in pairs:
        synth = _image_to_float_rgb(item.synth_path)
        real_post = _image_to_float_rgb(item.real_post_path)
        pre_img = _image_to_float_rgb(item.pre_path)
        mask01 = _mask_to_bool(item.mask_path)

        real_post, pre_img, mask01, resized = _align_to_reference(synth, real_post, pre_img, mask01)
        if resized:
            resized_count += 1

        outside01 = ~mask01

        masked_psnr = _masked_psnr(synth, real_post, mask01)
        masked_ssim = _masked_ssim(synth, real_post, mask01)
        outside_l1 = _masked_l1(synth, pre_img, outside01)
        outside_ssim = _masked_ssim(synth, pre_img, outside01)

        masked_psnr_vals.append(masked_psnr)
        masked_ssim_vals.append(masked_ssim)
        outside_l1_vals.append(outside_l1)
        outside_ssim_vals.append(outside_ssim)

        masked_lpips = float("nan")
        if lpips_eval is not None and args.compute_lpips:
            masked_lpips = lpips_eval.distance(synth, real_post, mask01=mask01)
            masked_lpips_vals.append(masked_lpips)

        if fidkid_eval is not None:
            fidkid_eval.update(real_img=real_post, fake_img=synth)

        if args.include_rows:
            per_row.append(
                {
                    "sample_id": item.sample_id,
                    "synth_seed": item.synth_seed,
                    "stage2_route": item.stage2_route,
                    "synth_path": _to_project_relative(item.synth_path, project_root),
                    "real_post_path": _to_project_relative(item.real_post_path, project_root),
                    "pre_path": _to_project_relative(item.pre_path, project_root),
                    "mask_path": _to_project_relative(item.mask_path, project_root),
                    "resized": resized,
                    "metrics": {
                        "masked_psnr": _to_jsonable(masked_psnr),
                        "masked_ssim": _to_jsonable(masked_ssim),
                        "outside_l1": _to_jsonable(outside_l1),
                        "outside_ssim": _to_jsonable(outside_ssim),
                        "masked_lpips": _to_jsonable(masked_lpips),
                    },
                }
            )

    masked_psnr_mean, masked_psnr_std, masked_psnr_n = _mean_std(masked_psnr_vals)
    masked_ssim_mean, masked_ssim_std, masked_ssim_n = _mean_std(masked_ssim_vals)
    outside_l1_mean, outside_l1_std, outside_l1_n = _mean_std(outside_l1_vals)
    outside_ssim_mean, outside_ssim_std, outside_ssim_n = _mean_std(outside_ssim_vals)
    masked_lpips_mean, masked_lpips_std, masked_lpips_n = _mean_std(masked_lpips_vals)

    fidkid_metrics = {"status": "disabled"}
    if fidkid_eval is not None:
        try:
            computed = fidkid_eval.compute()
            fidkid_metrics = {
                "status": "ok",
                **computed,
            }
        except Exception as exc:
            fidkid_metrics = {
                "status": "error",
                "reason": str(exc),
            }

    diversity_payload = {"status": "disabled"}
    if args.compute_diversity_lpips:
        diversity_payload = _compute_diversity_lpips(pairs, lpips_eval)

    summary = {
        "masked_psnr": {"mean": masked_psnr_mean, "std": masked_psnr_std, "n": masked_psnr_n},
        "masked_ssim": {"mean": masked_ssim_mean, "std": masked_ssim_std, "n": masked_ssim_n},
        "masked_lpips": {"mean": masked_lpips_mean, "std": masked_lpips_std, "n": masked_lpips_n},
        "outside_l1": {"mean": outside_l1_mean, "std": outside_l1_std, "n": outside_l1_n},
        "outside_ssim": {"mean": outside_ssim_mean, "std": outside_ssim_std, "n": outside_ssim_n},
    }

    payload = {
        "config": {
            "project_root": str(project_root),
            "synthetic_index": str(synthetic_index),
            "stage2_train_metadata": str(stage2_train_metadata),
            "stage2_train_root": str(stage2_train_root),
            "stage2_route": args.stage2_route,
            "synth_seeds": synth_seeds,
            "max_samples": args.max_samples,
            "sample_seed": args.sample_seed,
            "compute_lpips": args.compute_lpips,
            "compute_fid_kid": args.compute_fid_kid,
            "compute_diversity_lpips": args.compute_diversity_lpips,
            "lpips_net": args.lpips_net,
            "device": args.device,
        },
        "counts": {
            **counters,
            "pairs_evaluated": len(pairs),
            "resized_pairs": resized_count,
        },
        "optional_dependencies": {
            "lpips": lpips_status,
            "fid_kid": fidkid_status,
        },
        "summary": summary,
        "distribution_metrics": fidkid_metrics,
        "diversity_metrics": diversity_payload,
    }
    if args.include_rows:
        payload["rows"] = per_row

    output_json = Path(args.output_json).resolve()
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"quality metrics saved: {output_json}")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    if payload["distribution_metrics"].get("status") == "ok":
        print(json.dumps(payload["distribution_metrics"], ensure_ascii=False, indent=2))
    if payload["diversity_metrics"].get("status") == "ok":
        print(json.dumps(payload["diversity_metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
