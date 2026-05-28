# Data Contracts

Last updated: `2026-05-11`

This file records the active dataset formats used by the project. Keep generated
datasets isolated by experiment line; do not reuse `data_store/full/stage2/train`
for incompatible formats.

## Stage1 Building Inpaint Format

Active preview path:

```text
data_store/full/stage1_multisource_preview/
  images/
  masks/
  metadata.jsonl
  summary.json
```

Each sample is a single-temporal building inpainting row:

```json
{
  "condition_image": "images/whu_test_test_0002.png",
  "target_image": "images/whu_test_test_0002.png",
  "mask": "masks/whu_test_test_0002_building.png",
  "prompt": "satellite image of buildings",
  "dataset": "whu",
  "source_dataset": "WHU-Building-Dataset",
  "source_split": "test",
  "split": "train",
  "image_id": "whu_test_test_0002",
  "mask_pixels": 96101
}
```

Build command:

```bash
.venv/bin/python scripts/build_stage1_multisource_metadata.py \
  --config configs/stage2/pretrain/stage1_multisource_metadata_preview.yaml \
  --overwrite
```

Visual check command:

```bash
.venv/bin/python scripts/visualize_stage1_metadata_samples.py \
  --data_root data_store/full/stage1_multisource_preview \
  --metadata_path data_store/full/stage1_multisource_preview/metadata.jsonl \
  --output_dir results/dataset_visualization/stage1_multisource_preview
```

Notes:

1. `condition_image == target_image` for stage-1 domain adaptation.
2. WHU is already supported as direct 512 image/mask pairs.
3. INRIA support is implemented for 512 tiling after train labels download.
4. Zanzibar currently has summary and approximate overview visualization only; exact COG window extraction needs rasterio or GDAL.

## Raw xBD Input

Raw split roots:

1. `data_store/train`
2. `data_store/test`
3. `data_store/hold`
4. `data_store/tier3`

Expected split layout:

```text
data_store/<split>/
  images/
    <event>_<id>_pre_disaster.png
    <event>_<id>_post_disaster.png
  masks/
    <event>_<id>_post_disaster_rgb.png
    # or, for some hold data:
    <event>_<id>_post_disaster.png
```

RGB damage colors:

| Damage level | RGB |
|---|---|
| `no_damage` | `(180, 169, 150)` |
| `minor` | `(12, 185, 193)` |
| `major` | `(244, 137, 36)` |
| `destroyed` | `(248, 90, 64)` |

## Stage2 Legacy Full-Image Format

Legacy path:

```text
data_store/full/stage2/train/
  images/
  masks/
  target_composite/
  metadata.jsonl
```

Metadata fields:

```json
{
  "condition_image": "images/..._pre_disaster.png",
  "target_image": "images/..._post_disaster.png",
  "mask": "masks/..._post_disaster_rgb.png",
  "prompt": "...",
  "target_composite": "target_composite/..._composite.png"
}
```

Status on `2026-05-11`: this directory is contaminated by the v2 by-damage mask
generation run. `metadata.jsonl` still points to legacy `*_post_disaster_rgb.png`
masks, but `masks/` currently contains v2 `*_minor|major|destroyed.png` masks.
Do not train from this directory until it is rebuilt from raw xBD data.

Rebuild command for the legacy line:

```bash
.venv/bin/python scripts/build_stage2_metadata.py \
  --data_root data_store/full/stage2/train \
  --output data_store/full/stage2/train/metadata.jsonl
```

Only run that after restoring/copying the corresponding RGB masks into
`data_store/full/stage2/train/masks`.

## Stage2 By-Damage Full-Image Format

Active path for the new line:

```text
data_store/full/stage2_by_damage/train_all_levels/
  masks/
  metadata.jsonl
  summary.json
```

Each RGB damage color is extracted as an independent binary-mask sample. One
image pair can therefore produce up to three training rows: `minor`, `major`,
and `destroyed`.

Metadata fields:

```json
{
  "condition_image": "../../../train/images/..._pre_disaster.png",
  "target_image": "../../../train/images/..._post_disaster.png",
  "mask": "masks/..._minor.png",
  "prompt": "",
  "damage_level": "minor",
  "xbd_split": "train",
  "event_id": "hurricane-michael"
}
```

Build command:

```bash
.venv/bin/python scripts/build_stage2_metadata_v2.py \
  --output_root data_store/full/stage2_by_damage/train_all_levels \
  --splits train hold tier3 \
  --min_pixels 50 \
  --overwrite
```

Recommended split policy:

1. Use `train hold tier3` for Stage2 generative training.
2. Keep `test` out of Stage2 training if Stage3 final evaluation uses real xBD
   test. This avoids indirect test leakage through synthetic-data generation.
3. Use `prompt=""` for the no-prompt quality-ceiling and rank-capacity
   ablations.

## Stage3 Synthetic Pair Index

Synthetic pair generators write:

```text
data_store/full/stage3*/synthetic*/synthetic_index.jsonl
```

Required fields:

```json
{
  "sample_id": "...",
  "pre_image": "...",
  "post_image": "...",
  "label_mask": "...",
  "split": "train",
  "source_type": "synthetic",
  "stage2_route": "base->full",
  "synthetic_mode": "..."
}
```

The current Stage3 generation path should use soft blending by default:

```bash
--blend_mode soft --blend_sigma 15
```

Hard composite is retained only as a diagnostic baseline.
