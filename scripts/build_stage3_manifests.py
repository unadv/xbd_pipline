import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl

REQUIRED_FIELDS = [
    "sample_id",
    "pre_image",
    "post_image",
    "label_mask",
    "split",
    "source_type",
    "event_id",
    "fewshot_level",
    "synth_seed",
    "stage2_route",
]


def _parse_float_list(text: str) -> List[float]:
    vals = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        vals.append(float(token))
    if not vals:
        raise ValueError("empty float list")
    return vals


def _parse_int_list(text: str) -> List[int]:
    vals = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        vals.append(int(token))
    if not vals:
        raise ValueError("empty int list")
    return vals


def _level_tag(level: float) -> str:
    return f"{int(round(level * 100))}pct"


def _ratio_tag(ratio: float) -> str:
    return f"{ratio:.2f}".rstrip("0").rstrip(".").replace(".", "p")


def _to_project_relative(path: Path, project_root: Path) -> str:
    rp = path.resolve()
    try:
        return str(rp.relative_to(project_root.resolve()))
    except ValueError:
        return str(rp)


def _event_id(sample_id: str) -> str:
    return sample_id.split("_")[0]


def _stage2_rows_to_manifest_rows(
    metadata_path: Path,
    split_root: Path,
    split_name: str,
    stage2_route: str,
    project_root: Path,
) -> List[Dict]:
    rows = read_jsonl(str(metadata_path))
    out: List[Dict] = []
    for row in rows:
        sample_id = Path(row["target_image"]).stem
        pre = split_root / row["condition_image"]
        post = split_root / row["target_image"]
        label = split_root / "targets" / f"{sample_id}_target.png"

        if not pre.exists():
            raise FileNotFoundError(f"missing pre image: {pre}")
        if not post.exists():
            raise FileNotFoundError(f"missing post image: {post}")
        if not label.exists():
            raise FileNotFoundError(f"missing label mask: {label}")

        out.append(
            {
                "sample_id": sample_id,
                "pre_image": _to_project_relative(pre, project_root),
                "post_image": _to_project_relative(post, project_root),
                "label_mask": _to_project_relative(label, project_root),
                "split": split_name,
                "source_type": "real",
                "event_id": _event_id(sample_id),
                "fewshot_level": "full",
                "synth_seed": None,
                "stage2_route": stage2_route,
            }
        )
    return out


def _split_train_val(rows: Sequence[Dict], val_ratio: float, seed: int) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)
    by_event: Dict[str, List[Dict]] = defaultdict(list)
    for row in rows:
        by_event[row["event_id"]].append(row)

    train_pool: List[Dict] = []
    val_rows: List[Dict] = []

    for _, group in sorted(by_event.items(), key=lambda x: x[0]):
        if len(group) <= 1:
            train_pool.extend(group)
            continue
        n_val = int(round(len(group) * val_ratio))
        n_val = max(1, min(n_val, len(group) - 1))
        chosen_idx = set(rng.sample(range(len(group)), n_val))
        for idx, row in enumerate(group):
            if idx in chosen_idx:
                val_rows.append(row)
            else:
                train_pool.append(row)

    if not val_rows:
        n_val = max(1, int(round(len(rows) * val_ratio)))
        chosen = set(rng.sample(range(len(rows)), min(n_val, len(rows) - 1)))
        train_pool = [r for i, r in enumerate(rows) if i not in chosen]
        val_rows = [r for i, r in enumerate(rows) if i in chosen]

    return train_pool, val_rows


def _event_stratified_sample(rows: Sequence[Dict], n: int, seed: int) -> List[Dict]:
    if n >= len(rows):
        return list(rows)

    rng = random.Random(seed)
    by_event: Dict[str, List[Dict]] = defaultdict(list)
    for row in rows:
        by_event[row["event_id"]].append(row)

    events = sorted(by_event.keys())
    total = len(rows)

    quotas: Dict[str, int] = {}
    fractions = []
    allocated = 0
    for event in events:
        group_size = len(by_event[event])
        exact = n * group_size / total
        base = int(math.floor(exact))
        base = min(base, group_size)
        quotas[event] = base
        allocated += base
        fractions.append((exact - base, event))

    left = n - allocated
    fractions.sort(reverse=True)
    for _, event in fractions:
        if left <= 0:
            break
        if quotas[event] < len(by_event[event]):
            quotas[event] += 1
            left -= 1

    selected: List[Dict] = []
    selected_ids = set()
    for event in events:
        k = quotas[event]
        if k <= 0:
            continue
        group = by_event[event]
        chosen = rng.sample(group, k)
        selected.extend(chosen)
        selected_ids.update(r["sample_id"] for r in chosen)

    if len(selected) < n:
        remainder = [r for r in rows if r["sample_id"] not in selected_ids]
        extra = rng.sample(remainder, n - len(selected))
        selected.extend(extra)
    elif len(selected) > n:
        selected = rng.sample(selected, n)

    return selected


def _with_split_and_level(rows: Sequence[Dict], split: str, level_tag: str) -> List[Dict]:
    out = []
    for row in rows:
        item = dict(row)
        item["split"] = split
        item["fewshot_level"] = level_tag
        out.append(item)
    return out


def _validate_manifest(rows: Sequence[Dict]):
    for idx, row in enumerate(rows):
        missing = [k for k in REQUIRED_FIELDS if k not in row]
        if missing:
            raise ValueError(f"manifest row {idx} missing fields: {missing}")
        if row["source_type"] not in {"real", "synthetic"}:
            raise ValueError(f"manifest row {idx} invalid source_type: {row['source_type']}")
        if row["split"] not in {"train", "val", "test"}:
            raise ValueError(f"manifest row {idx} invalid split: {row['split']}")


def _write_manifest(path: Path, rows: Sequence[Dict]) -> int:
    _validate_manifest(rows)
    return write_jsonl(str(path), rows)


def cmd_build_real(args):
    project_root = Path(args.project_root).resolve()
    stage2_root = Path(args.stage2_root).resolve()
    output_root = Path(args.output_root).resolve()

    train_metadata = Path(args.train_metadata).resolve() if args.train_metadata else stage2_root / "train" / "metadata.jsonl"
    test_metadata = Path(args.test_metadata).resolve() if args.test_metadata else stage2_root / "test" / "metadata.jsonl"

    train_rows = _stage2_rows_to_manifest_rows(
        metadata_path=train_metadata,
        split_root=stage2_root / "train",
        split_name="train",
        stage2_route=args.stage2_route,
        project_root=project_root,
    )
    test_rows = _stage2_rows_to_manifest_rows(
        metadata_path=test_metadata,
        split_root=stage2_root / "test",
        split_name="test",
        stage2_route=args.stage2_route,
        project_root=project_root,
    )

    train_pool, val_rows = _split_train_val(train_rows, val_ratio=args.val_ratio, seed=2026)

    manifests_root = output_root / "manifests"
    base_root = manifests_root / "base"
    base_root.mkdir(parents=True, exist_ok=True)

    _write_manifest(base_root / "train_pool_real.jsonl", _with_split_and_level(train_pool, "train", "full"))
    _write_manifest(base_root / "val_real.jsonl", _with_split_and_level(val_rows, "val", "full"))
    _write_manifest(base_root / "test_real.jsonl", _with_split_and_level(test_rows, "test", "full"))

    all_real = _with_split_and_level(train_pool, "train", "full") + _with_split_and_level(val_rows, "val", "full") + _with_split_and_level(test_rows, "test", "full")
    _write_manifest(output_root / "stage3_manifest.jsonl", all_real)

    levels = _parse_float_list(args.fewshot_levels)
    seeds = _parse_int_list(args.seeds)

    index = {
        "levels": levels,
        "seeds": seeds,
        "train_pool": len(train_pool),
        "val": len(val_rows),
        "test": len(test_rows),
        "experiments": {},
    }

    for level in levels:
        level_tag = _level_tag(level)
        for seed in seeds:
            n_samples = max(1, int(round(level * len(train_pool))))
            sampled = _event_stratified_sample(train_pool, n_samples, seed)

            exp_root = manifests_root / level_tag / f"seed_{seed}"
            exp_root.mkdir(parents=True, exist_ok=True)

            train_path = exp_root / "train_real.jsonl"
            val_path = exp_root / "val_real.jsonl"
            test_path = exp_root / "test_real.jsonl"

            train_rows_exp = _with_split_and_level(sampled, "train", level_tag)
            val_rows_exp = _with_split_and_level(val_rows, "val", level_tag)
            test_rows_exp = _with_split_and_level(test_rows, "test", level_tag)

            _write_manifest(train_path, train_rows_exp)
            _write_manifest(val_path, val_rows_exp)
            _write_manifest(test_path, test_rows_exp)

            summary = {
                "fewshot_level": level_tag,
                "seed": seed,
                "train_real": len(train_rows_exp),
                "val_real": len(val_rows_exp),
                "test_real": len(test_rows_exp),
            }
            (exp_root / "summary_real.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

            index["experiments"][f"{level_tag}/seed_{seed}"] = {
                "train_real": str(train_path),
                "val_real": str(val_path),
                "test_real": str(test_path),
                "count": len(train_rows_exp),
            }

    (manifests_root / "manifest_index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"stage3 real manifests built: {manifests_root}")
    print(f"train_pool={len(train_pool)} val={len(val_rows)} test={len(test_rows)}")


def _load_synthetic_index(path: Path, stage2_route: str) -> Dict[str, List[Dict]]:
    rows = read_jsonl(str(path)) if path.exists() else []
    by_sample: Dict[str, List[Dict]] = defaultdict(list)
    for row in rows:
        if row.get("source_type") != "synthetic":
            continue
        if row.get("split") != "train":
            continue
        if row.get("stage2_route") != stage2_route:
            continue
        by_sample[row["sample_id"]].append(row)

    for sample_id in by_sample:
        by_sample[sample_id] = sorted(by_sample[sample_id], key=lambda x: int(x.get("synth_seed") or 0))
    return by_sample


def _select_synthetic_rows(real_rows: List[Dict], synth_by_sample: Dict[str, List[Dict]], ratio: float, seed: int) -> List[Dict]:
    if ratio <= 0:
        return []

    rng = random.Random(seed)
    total_real = len(real_rows)
    target = int(round(total_real * ratio))
    if target <= 0:
        return []

    available_real = [r for r in real_rows if synth_by_sample.get(r["sample_id"])]
    if not available_real:
        return []

    selected: List[Dict] = []

    if ratio <= 1.0:
        chosen = rng.sample(available_real, min(target, len(available_real)))
        for row in chosen:
            candidates = synth_by_sample[row["sample_id"]]
            selected.append(dict(rng.choice(candidates)))
        while len(selected) < target:
            row = rng.choice(chosen)
            selected.append(dict(rng.choice(synth_by_sample[row["sample_id"]])))
    else:
        for row in available_real:
            candidates = synth_by_sample[row["sample_id"]]
            selected.append(dict(rng.choice(candidates)))
            if len(selected) >= target:
                break
        flat_candidates = []
        for row in available_real:
            for syn in synth_by_sample[row["sample_id"]]:
                flat_candidates.append(syn)
        while len(selected) < target:
            selected.append(dict(rng.choice(flat_candidates)))

    return selected[:target]


def cmd_build_mixed(args):
    output_root = Path(args.output_root).resolve()
    manifests_root = output_root / "manifests"
    synth_index_path = Path(args.synthetic_index).resolve()

    synth_by_sample = _load_synthetic_index(synth_index_path, args.stage2_route)
    if not synth_by_sample:
        raise RuntimeError(
            f"no synthetic entries found for route={args.stage2_route} in index={synth_index_path}"
        )

    levels = _parse_float_list(args.fewshot_levels)
    seeds = _parse_int_list(args.seeds)
    ratios = _parse_float_list(args.ratios)

    generated = 0
    for level in levels:
        level_tag = _level_tag(level)
        for seed in seeds:
            exp_root = manifests_root / level_tag / f"seed_{seed}"
            train_real_path = exp_root / "train_real.jsonl"
            if not train_real_path.exists():
                raise FileNotFoundError(f"missing real manifest: {train_real_path}")

            train_real_rows = read_jsonl(str(train_real_path))
            for ratio in ratios:
                ratio_tag = _ratio_tag(ratio)
                synth_rows = _select_synthetic_rows(
                    real_rows=train_real_rows,
                    synth_by_sample=synth_by_sample,
                    ratio=ratio,
                    seed=(seed * 1000 + int(round(level * 10000)) + int(round(ratio * 100))),
                )
                for row in synth_rows:
                    row["fewshot_level"] = level_tag
                    row["split"] = "train"
                    row["source_type"] = "synthetic"
                    row["stage2_route"] = args.stage2_route

                mixed_rows = list(train_real_rows) + synth_rows
                out_path = exp_root / f"train_mix_ratio_{ratio_tag}.jsonl"
                _write_manifest(out_path, mixed_rows)

                summary = {
                    "fewshot_level": level_tag,
                    "seed": seed,
                    "ratio": ratio,
                    "train_real": len(train_real_rows),
                    "train_synthetic": len(synth_rows),
                    "train_total": len(mixed_rows),
                    "stage2_route": args.stage2_route,
                }
                (exp_root / f"summary_mix_ratio_{ratio_tag}.json").write_text(
                    json.dumps(summary, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                generated += 1

    print(f"stage3 mixed manifests built: {generated} files")


def build_parser():
    p = argparse.ArgumentParser(description="Build Stage3 manifests for few-shot experiments")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_real = sub.add_parser("build-real", help="build real-only train/val/test manifests")
    p_real.add_argument("--stage2_root", type=str, default="data_store/full/stage2")
    p_real.add_argument("--output_root", type=str, default="data_store/full/stage3")
    p_real.add_argument("--train_metadata", type=str, default=None)
    p_real.add_argument("--test_metadata", type=str, default=None)
    p_real.add_argument("--fewshot_levels", type=str, default="0.01,0.05,0.10")
    p_real.add_argument("--seeds", type=str, default="42,43,44")
    p_real.add_argument("--val_ratio", type=float, default=0.1)
    p_real.add_argument("--stage2_route", type=str, default="stage1_full->full")
    p_real.add_argument("--project_root", type=str, default=str(ROOT))
    p_real.set_defaults(func=cmd_build_real)

    p_mix = sub.add_parser("build-mixed", help="compose real+synth mixed train manifests")
    p_mix.add_argument("--output_root", type=str, default="data_store/full/stage3")
    p_mix.add_argument("--synthetic_index", type=str, default="data_store/full/stage3/synthetic/synthetic_index.jsonl")
    p_mix.add_argument("--fewshot_levels", type=str, default="0.01,0.05,0.10")
    p_mix.add_argument("--seeds", type=str, default="42,43,44")
    p_mix.add_argument("--ratios", type=str, default="0.5,1.0,2.0")
    p_mix.add_argument("--stage2_route", type=str, default="stage1_full->full")
    p_mix.set_defaults(func=cmd_build_mixed)

    return p


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
