#!/usr/bin/env python3
"""Build audited 1% split B/C packs with the fixed 89 NeDS samples."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REAL_ROOT = ROOT / "data_store/stage3/fewshot_split_robust"
NEDS = ROOT / "data_store/stage3/fewshot_flux_g1/synth_neds"
OUT_ROOT = ROOT / "data_store/stage3/fewshot_neds_split_robust"
SPLITS = ("splitB", "splitC")
N = 89


def post_stems(root: Path) -> set[str]:
    suffix = "_post_disaster.png"
    return {p.name[: -len(suffix)] for p in (root / "images").glob(f"*{suffix}")}


def link_checked(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(destination):
        if not destination.is_symlink() or destination.resolve() != source.resolve():
            raise RuntimeError(f"Existing path differs from requested link: {destination}")
        return
    destination.symlink_to(source)


def link_tree(source: Path, destination: Path) -> None:
    for folder in ("images", "targets"):
        for path in sorted((source / folder).glob("*.png")):
            link_checked(path, destination / folder / path.name)


def main() -> None:
    neds_stems = post_stems(NEDS)
    if len(neds_stems) != N:
        raise RuntimeError(f"Expected {N} NeDS pairs, found {len(neds_stems)}")

    neds_sources = {re.sub(r"_neds\d+$", "", stem) for stem in neds_stems}
    audit = {
        "protocol": "same real splits/evaluation sets as FLUX robustness experiment; fixed NeDS samples",
        "synthetic_count": len(neds_stems),
        "splits": {},
    }
    for split_name in SPLITS:
        real_pack = REAL_ROOT / f"real_{split_name}"
        out_pack = OUT_ROOT / f"neds_{split_name}"
        link_tree(real_pack / "train", out_pack / "train")
        link_tree(NEDS, out_pack / "train")
        link_tree(real_pack / "hold", out_pack / "hold")
        link_tree(real_pack / "test", out_pack / "test")

        real_stems = post_stems(real_pack / "train")
        train_stems = post_stems(out_pack / "train")
        hold_stems = post_stems(out_pack / "hold")
        test_stems = post_stems(out_pack / "test")
        if len(real_stems) != N or len(train_stems) != 2 * N:
            raise RuntimeError(f"Unexpected train count for {split_name}")
        if real_stems & (hold_stems | test_stems):
            raise RuntimeError(f"Real/evaluation leakage in {split_name}")
        if neds_sources & (hold_stems | test_stems):
            raise RuntimeError(f"NeDS-source/evaluation leakage in {split_name}")
        audit["splits"][split_name] = {
            "real_count": len(real_stems),
            "neds_count": len(neds_stems),
            "mixed_count": len(train_stems),
            "hold_count": len(hold_stems),
            "test_count": len(test_stems),
            "real_evaluation_leak_count": 0,
            "neds_source_evaluation_leak_count": 0,
        }

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "audit_summary.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
