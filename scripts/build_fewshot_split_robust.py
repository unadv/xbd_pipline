#!/usr/bin/env python3
"""Build reproducible 1% xBD split-robustness packs.

The validation/test sets and the 89 FLUX synthetic pairs are fixed.  Only the
89 labeled real training tiles are resampled, with event-stratified sampling.
This isolates uncertainty caused by the labeled-data draw.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REAL_POOL = ROOT / "data_store/stage3/xview2_E1_real_only/train"
REFERENCE = ROOT / "data_store/stage3/xview2_G1_real_1pct"
SYNTH = ROOT / "data_store/stage3/fewshot_flux_g1/synth_flux"
OUT_ROOT = ROOT / "data_store/stage3/fewshot_split_robust"
N_REAL = 89
SPLITS = {"splitB": 7, "splitC": 99}


def stem_from_target(path: Path) -> str:
    suffix = "_post_disaster_target.png"
    if not path.name.endswith(suffix):
        raise ValueError(f"Unexpected target name: {path}")
    return path.name[: -len(suffix)]


def event_from_stem(stem: str) -> str:
    match = re.match(r"(.+)_\d+$", stem)
    if not match:
        raise ValueError(f"Cannot parse event from stem: {stem}")
    return match.group(1)


def post_stems(dataset_root: Path, split: str) -> set[str]:
    suffix = "_post_disaster.png"
    return {
        path.name[: -len(suffix)]
        for path in (dataset_root / split / "images").glob(f"*{suffix}")
    }


def event_stratified_sample(rows: list[dict[str, str]], n: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["event_id"]].append(row)

    quotas: dict[str, int] = {}
    fractions: list[tuple[float, str]] = []
    allocated = 0
    for event_id in sorted(grouped):
        exact = n * len(grouped[event_id]) / len(rows)
        base = min(math.floor(exact), len(grouped[event_id]))
        quotas[event_id] = base
        allocated += base
        fractions.append((exact - base, event_id))

    remaining = n - allocated
    for _, event_id in sorted(fractions, reverse=True):
        if remaining == 0:
            break
        if quotas[event_id] < len(grouped[event_id]):
            quotas[event_id] += 1
            remaining -= 1

    selected: list[dict[str, str]] = []
    for event_id in sorted(grouped):
        selected.extend(rng.sample(grouped[event_id], quotas[event_id]))
    if len(selected) != n:
        raise RuntimeError(f"Sampling produced {len(selected)} rows, expected {n}")
    return sorted(selected, key=lambda row: (row["event_id"], row["stem"]))


def link_checked(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(destination):
        if not destination.is_symlink() or destination.resolve() != source.resolve():
            raise RuntimeError(f"Existing path does not match requested link: {destination}")
        return
    destination.symlink_to(source)


def link_pair(source_root: Path, destination_root: Path, stem: str) -> None:
    for folder, suffixes in {
        "images": ("pre_disaster.png", "post_disaster.png"),
        "targets": ("pre_disaster_target.png", "post_disaster_target.png"),
    }.items():
        for suffix in suffixes:
            link_checked(source_root / folder / f"{stem}_{suffix}", destination_root / folder / f"{stem}_{suffix}")


def validate_pack(pack_root: Path, expected_train_stems: set[str], expected_train_count: int) -> None:
    actual_train_stems = post_stems(pack_root, "train")
    if len(actual_train_stems) != expected_train_count or not expected_train_stems <= actual_train_stems:
        raise RuntimeError(
            f"Invalid train pack {pack_root}: count={len(actual_train_stems)}, "
            f"expected={expected_train_count}"
        )
    for split in ("hold", "test"):
        actual = post_stems(pack_root, split)
        reference = post_stems(REFERENCE, split)
        if actual != reference:
            raise RuntimeError(f"{split} set differs from frozen reference in {pack_root}")


def main() -> None:
    reference_events = {event_from_stem(stem) for stem in post_stems(REFERENCE, "train")}
    rows = []
    for path in sorted((REAL_POOL / "targets").glob("*_post_disaster_target.png")):
        stem = stem_from_target(path)
        event_id = event_from_stem(stem)
        if event_id in reference_events:
            rows.append({"stem": stem, "event_id": event_id})
    if len(reference_events) != 19 or len(rows) != 9168:
        raise RuntimeError(f"Unexpected sampling pool: events={len(reference_events)}, rows={len(rows)}")

    synth_stems = post_stems(SYNTH.parent, "synth_flux")
    if len(synth_stems) != N_REAL:
        raise RuntimeError(f"Expected {N_REAL} synthetic pairs, found {len(synth_stems)}")

    eval_stems = post_stems(REFERENCE, "hold") | post_stems(REFERENCE, "test")
    synth_source_stems = {re.sub(r"_flux\d+$", "", stem) for stem in synth_stems}
    if synth_source_stems & eval_stems:
        raise RuntimeError("Synthetic source tiles overlap the frozen evaluation sets")

    split_rows = {
        split_name: event_stratified_sample(rows, N_REAL, sample_seed)
        for split_name, sample_seed in SPLITS.items()
    }
    selected_sets = {
        split_name: {row["stem"] for row in selected}
        for split_name, selected in split_rows.items()
    }
    selected_sets["splitA"] = post_stems(REFERENCE, "train")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_ROOT / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("split", "sample_seed", "rank", "event_id", "stem"))
        writer.writeheader()
        for split_name, selected in split_rows.items():
            for rank, row in enumerate(selected):
                writer.writerow(
                    {
                        "split": split_name,
                        "sample_seed": SPLITS[split_name],
                        "rank": rank,
                        **row,
                    }
                )

    for split_name, selected in split_rows.items():
        real_pack = OUT_ROOT / f"real_{split_name}"
        mix_pack = OUT_ROOT / f"mix_{split_name}"
        real_stems = selected_sets[split_name]

        for row in selected:
            link_pair(REAL_POOL, real_pack / "train", row["stem"])
            link_pair(REAL_POOL, mix_pack / "train", row["stem"])
        for path in sorted((SYNTH / "images").glob("*.png")):
            link_checked(path, mix_pack / "train/images" / path.name)
        for path in sorted((SYNTH / "targets").glob("*.png")):
            link_checked(path, mix_pack / "train/targets" / path.name)
        for eval_split in ("hold", "test"):
            for folder in ("images", "targets"):
                for path in sorted((REFERENCE / eval_split / folder).glob("*.png")):
                    link_checked(path, real_pack / eval_split / folder / path.name)
                    link_checked(path, mix_pack / eval_split / folder / path.name)

        if real_stems & eval_stems:
            raise RuntimeError(f"Real/evaluation leakage detected in {split_name}")
        validate_pack(real_pack, real_stems, N_REAL)
        validate_pack(mix_pack, real_stems | synth_stems, 2 * N_REAL)

    overlap = {}
    split_names = ("splitA", "splitB", "splitC")
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            overlap[f"{left}_{right}"] = len(selected_sets[left] & selected_sets[right])

    summary = {
        "protocol": "fixed synth/evaluation sets; resampled event-stratified real labels",
        "real_count_per_split": N_REAL,
        "synthetic_count_per_mixed_split": N_REAL,
        "sampling_pool_count": len(rows),
        "event_count": len(reference_events),
        "sampling_seeds": SPLITS,
        "real_split_overlap_counts": overlap,
        "evaluation_count": {
            split: len(post_stems(REFERENCE, split)) for split in ("hold", "test")
        },
        "real_evaluation_leak_count": 0,
        "synthetic_source_evaluation_leak_count": 0,
    }
    (OUT_ROOT / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Built and audited packs under {OUT_ROOT}")


if __name__ == "__main__":
    main()
