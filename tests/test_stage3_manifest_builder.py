import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from common.io import read_jsonl, write_jsonl
from scripts import build_stage3_manifests as builder


def _write_rgb(path: Path, size=(8, 8), color=(10, 20, 30)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def _write_label(path: Path, size=(8, 8)):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("L", size)
    data = []
    for i in range(size[0] * size[1]):
        data.append(2 if i % 3 == 0 else 0)
    img.putdata(data)
    img.save(path)


def _build_fake_stage2(root: Path):
    stage2 = root / "data_store_full" / "stage2"
    train = stage2 / "train"
    test = stage2 / "test"

    train_rows = []
    test_rows = []

    for split_root, rows, n, prefix in [
        (train, train_rows, 12, "hurricane-alpha"),
        (test, test_rows, 6, "hurricane-beta"),
    ]:
        for i in range(n):
            sid = f"{prefix}_{i:08d}"
            pre_name = f"{sid}_pre_disaster.png"
            post_name = f"{sid}_post_disaster.png"
            mask_name = f"{sid}_post_disaster_rgb.png"

            _write_rgb(split_root / "images" / pre_name)
            _write_rgb(split_root / "images" / post_name)
            _write_rgb(split_root / "masks" / mask_name, color=(255, 255, 255))
            _write_label(split_root / "targets" / f"{sid}_post_disaster_target.png")

            rows.append(
                {
                    "condition_image": f"images/{pre_name}",
                    "target_image": f"images/{post_name}",
                    "mask": f"masks/{mask_name}",
                    "prompt": "dummy",
                    "target_composite": f"target_composite/{sid}_post_disaster_composite.png",
                }
            )

    write_jsonl(str(train / "metadata.jsonl"), train_rows)
    write_jsonl(str(test / "metadata.jsonl"), test_rows)
    return stage2


def test_level_and_ratio_tags():
    assert builder._level_tag(0.01) == "1pct"
    assert builder._level_tag(0.10) == "10pct"
    assert builder._ratio_tag(0.5) == "0p5"
    assert builder._ratio_tag(1.0) == "1"


def test_build_real_and_mixed_manifests(tmp_path: Path):
    stage2_root = _build_fake_stage2(tmp_path)
    output_root = tmp_path / "data_store_full" / "stage3"

    args_real = SimpleNamespace(
        stage2_root=str(stage2_root),
        output_root=str(output_root),
        train_metadata=None,
        test_metadata=None,
        fewshot_levels="0.10",
        seeds="42",
        val_ratio=0.2,
        stage2_route="stage1_full->full",
        project_root=str(tmp_path),
    )
    builder.cmd_build_real(args_real)

    train_manifest = output_root / "manifests" / "10pct" / "seed_42" / "train_real.jsonl"
    val_manifest = output_root / "manifests" / "10pct" / "seed_42" / "val_real.jsonl"
    test_manifest = output_root / "manifests" / "10pct" / "seed_42" / "test_real.jsonl"

    assert train_manifest.exists()
    assert val_manifest.exists()
    assert test_manifest.exists()

    train_rows = read_jsonl(str(train_manifest))
    assert len(train_rows) >= 1
    for row in train_rows:
        for key in builder.REQUIRED_FIELDS:
            assert key in row
        assert row["source_type"] == "real"
        assert row["split"] == "train"

    synth_index = output_root / "synthetic" / "synthetic_index.jsonl"
    synth_rows = []
    for row in train_rows:
        synth_rows.append(
            {
                "sample_id": row["sample_id"],
                "pre_image": row["pre_image"],
                "post_image": row["post_image"],
                "label_mask": row["label_mask"],
                "split": "train",
                "source_type": "synthetic",
                "event_id": row["event_id"],
                "fewshot_level": row["fewshot_level"],
                "synth_seed": 1001,
                "stage2_route": "stage1_full->full",
            }
        )
    write_jsonl(str(synth_index), synth_rows)

    args_mix = SimpleNamespace(
        output_root=str(output_root),
        synthetic_index=str(synth_index),
        fewshot_levels="0.10",
        seeds="42",
        ratios="1.0",
        stage2_route="stage1_full->full",
    )
    builder.cmd_build_mixed(args_mix)

    mix_manifest = output_root / "manifests" / "10pct" / "seed_42" / "train_mix_ratio_1.jsonl"
    assert mix_manifest.exists()
    mixed_rows = read_jsonl(str(mix_manifest))
    assert len(mixed_rows) == len(train_rows) * 2
    assert any(r["source_type"] == "synthetic" for r in mixed_rows)
