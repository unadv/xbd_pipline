#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

export RUN_GROUP="stage3_binary_main_overnight_20260402"
export STAGE2_ROOT="data_store/full/stage2"
export STAGE3_ROOT="data_store/full/stage3_pilot_20260329_ft40000"
export XVIEW2_PACK_ROOT="data_store/full/stage3_pilot_20260329_ft40000/xview2_packs/$RUN_GROUP"
export OUTPUT_ROOT="output/stage3/$RUN_GROUP"
export RESULTS_ROOT="results/stage3/$RUN_GROUP"
export LOGS_ROOT="logs/stage3/$RUN_GROUP"
export SYNTH_OUTPUT_ROOT="data_store/full/stage3_pilot_20260329_ft40000/synthetic_pairs_$RUN_GROUP"

export CONFIG_PATH="configs/stage3/changeos_binary_damage_r50.py"
export FEWSHOT_LEVELS="0.01,0.05,0.10"
export TRAIN_SEEDS="42,43,44"
export SYNTH_SEEDS="1001"
export ABLATION_RATIOS="0.5,1.0,2.0"
export MAIN_RATIO="1.0"
export ABLATION_LEVEL_TAG="5pct"
export MILESTONES="300,600"

export STAGE2_ROUTE="base->full"
export STAGE2_BASE_MODEL="weights/base/stable-diffusion-inpainting"
export STAGE2_FULL_UNET_PATH="output/stage2/stage2_parallel_20260328_shellbg_clean/stage2-inpaint-base-full-instance-damage/final/unet"
export STAGE2_INTACT_LORA_PATH="output/stage2/default/stage2-inpaint-intact-base-lora/final"
export STAGE2_SYNTH_RESOLUTION="1024"
export STAGE2_SYNTH_OVERWRITE="false"

export STAGE3_BATCH_SIZE="2"
export STAGE3_NUM_WORKERS="2"
export MIXED_PRECISION="fp16"
export SKIP_EXISTING="true"
export EVAL_PROTOCOL="binary"

# NOTE: Binary damage config uses 3 classes, while the base ChangeOS checkpoint was trained with 5-class dam head.
# Directly loading it will fail with a size-mismatch error on `head.dam_cls.cls.*`.
# We generate a filtered init checkpoint that drops the mismatched dam-head classifier weights.
export INIT_CHECKPOINT_RAW="/media/csudxy504/zl/xbd_pipeline_v3/output/stage3/stage3_changeos_repro_r50/changeos_r50_full_train_repro_cachefix_holdcb_v1/checkpoint-40000.pth"
export INIT_CHECKPOINT_FILTERED="output/stage3/init_ckpts/changeos_r50_ckpt40000_drop_damhead.pth"
if [[ ! -f "$INIT_CHECKPOINT_FILTERED" ]]; then
  echo "[init] building filtered init checkpoint: $INIT_CHECKPOINT_FILTERED"
  "$PROJECT_ROOT/.venv/bin/python" - <<'PY'
import torch
from pathlib import Path

src = Path(r"/media/csudxy504/zl/xbd_pipeline_v3/output/stage3/stage3_changeos_repro_r50/changeos_r50_full_train_repro_cachefix_holdcb_v1/checkpoint-40000.pth")
dst = Path(r"output/stage3/init_ckpts/changeos_r50_ckpt40000_drop_damhead.pth")

obj = torch.load(src, map_location="cpu")
if not isinstance(obj, dict) or "model" not in obj or not isinstance(obj["model"], dict):
    raise SystemExit(f"unexpected checkpoint structure: {type(obj)} keys={list(obj)[:10] if isinstance(obj, dict) else ''}")

model = obj["model"]
removed = []
for k in list(model.keys()):
    if k.startswith("head.dam_cls.cls."):
        removed.append(k)
        model.pop(k)

dst.parent.mkdir(parents=True, exist_ok=True)
torch.save(obj, dst)
print(f"[init] wrote {dst} (removed={removed})")
PY
fi
export INIT_CHECKPOINT="$INIT_CHECKPOINT_FILTERED"

bash scripts/run_stage3_ablation.sh
