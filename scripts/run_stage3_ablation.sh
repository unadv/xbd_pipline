#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"

RUN_GROUP="${RUN_GROUP:-stage3_changeos_ablation_v2}"
DATA_VARIANT="${DATA_VARIANT:-full}"
ARTIFACT_ROOTS="${ARTIFACT_ROOTS:-output=output,results=results,logs=logs,data_store=data_store}"
source "$PROJECT_ROOT/common/sh/layout.sh"
layout_init

STAGE2_ROOT="${STAGE2_ROOT:-$(layout_data_stage_dir stage2 "$DATA_VARIANT")}" 
STAGE3_ROOT="${STAGE3_ROOT:-$(layout_data_stage_dir stage3 "$DATA_VARIANT")}" 
XVIEW2_PACK_ROOT="${XVIEW2_PACK_ROOT:-$STAGE3_ROOT/xview2_packs/$RUN_GROUP}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$(layout_output_stage_dir stage3)}"
RESULTS_ROOT="${RESULTS_ROOT:-$(layout_results_stage_dir stage3)}"
LOGS_ROOT="${LOGS_ROOT:-$(layout_logs_stage_dir stage3)}"
CONFIG_PATH="${CONFIG_PATH:-configs/stage3/changeos_cos_r50.py}"
SYNTH_MODE="${SYNTH_MODE:-two_step}"
SYNTH_OUTPUT_ROOT="${SYNTH_OUTPUT_ROOT:-$STAGE3_ROOT/synthetic_pairs}"
GENERATE_SYNTH="${GENERATE_SYNTH:-true}"

FEWSHOT_LEVELS="${FEWSHOT_LEVELS:-0.01,0.05,0.10}"
TRAIN_SEEDS="${TRAIN_SEEDS:-42,43,44}"
SYNTH_SEEDS="${SYNTH_SEEDS:-1001,1002,1003}"
ABLATION_RATIOS="${ABLATION_RATIOS:-0.5,1.0,2.0}"
MAIN_RATIO="${MAIN_RATIO:-1.0}"
ABLATION_LEVEL_TAG="${ABLATION_LEVEL_TAG:-5pct}"
MILESTONES="${MILESTONES:-2000,4000,6000,8000}"
THRESHOLD="${THRESHOLD:-0.5}"
EVAL_PROTOCOL="${EVAL_PROTOCOL:-xview2}"   # xview2 | binary
EVAL_INFERENCE_MODE="${EVAL_INFERENCE_MODE:-object}"
INIT_SOURCE="${INIT_SOURCE:-imagenet}"     # scratch | imagenet | checkpoint | xbd_pretrained
INIT_CHECKPOINT="${INIT_CHECKPOINT:-}"
XBD_PRETRAINED_CHECKPOINT="${XBD_PRETRAINED_CHECKPOINT:-}"

STAGE2_ROUTE="${STAGE2_ROUTE:-base->full}"
STAGE2_BASE_MODEL="${STAGE2_BASE_MODEL:-weights/base/stable-diffusion-inpainting}"
STAGE2_RUN_GROUP="${STAGE2_RUN_GROUP:-full_4000}"
STAGE2_FULL_UNET_PATH="${STAGE2_FULL_UNET_PATH:-$PROJECT_ROOT/$ART_ROOT_OUTPUT/stage2/$STAGE2_RUN_GROUP/stage2-inpaint-base-full/final/unet}"
STAGE2_INTACT_LORA_PATH="${STAGE2_INTACT_LORA_PATH:-$PROJECT_ROOT/$ART_ROOT_OUTPUT/stage2/$STAGE2_RUN_GROUP/stage2-inpaint-intact-base-lora/final}"
STAGE2_SYNTH_RESOLUTION="${STAGE2_SYNTH_RESOLUTION:-1024}"
STAGE2_SYNTH_OVERWRITE="${STAGE2_SYNTH_OVERWRITE:-true}"
if [[ ! -d "$STAGE2_FULL_UNET_PATH" && -d "$PROJECT_ROOT/output_full_4000/stage2-inpaint-base-full/final/unet" ]]; then
  STAGE2_FULL_UNET_PATH="$PROJECT_ROOT/output_full_4000/stage2-inpaint-base-full/final/unet"
fi
if [[ ! -d "$STAGE2_INTACT_LORA_PATH" && -d "$PROJECT_ROOT/output_full_4000/stage2-inpaint-intact-base-lora/final" ]]; then
  STAGE2_INTACT_LORA_PATH="$PROJECT_ROOT/output_full_4000/stage2-inpaint-intact-base-lora/final"
fi

REBUILD_ENV="${REBUILD_ENV:-false}"
DRY_RUN="${DRY_RUN:-false}"
SKIP_EXISTING="${SKIP_EXISTING:-false}"
PACK_LINK_MODE="${PACK_LINK_MODE:-hardlink}"

STAGE3_BATCH_SIZE="${STAGE3_BATCH_SIZE:-}"
STAGE3_NUM_WORKERS="${STAGE3_NUM_WORKERS:-}"
MIXED_PRECISION="${MIXED_PRECISION:-fp16}"

INTACT_PROMPT="${INTACT_PROMPT:-high-resolution satellite image of intact urban buildings, intact rooftops, top-down nadir view, no damage, no debris}"
DAMAGE_PROMPT="${DAMAGE_PROMPT:-high-resolution satellite image of damaged urban buildings, debris, collapsed roofs, top-down nadir view}"
SPARSE_THRESHOLD="${SPARSE_THRESHOLD:-0.01}"
MIN_COMPONENTS="${MIN_COMPONENTS:-5}"
MAX_COMPONENTS="${MAX_COMPONENTS:-25}"
MIN_COMPONENT_AREA="${MIN_COMPONENT_AREA:-36}"
MAX_COMPONENT_AREA="${MAX_COMPONENT_AREA:-5000}"

split_csv() {
  local csv="$1"
  IFS=',' read -r -a arr <<< "$csv"
  for i in "${!arr[@]}"; do
    arr[$i]="$(echo "${arr[$i]}" | xargs)"
  done
  echo "${arr[@]}"
}

level_tag() {
  "$PYTHON_BIN" - "$1" <<'PY'
import sys
v=float(sys.argv[1])
print(f"{int(round(v*100))}pct")
PY
}

ratio_tag() {
  "$PYTHON_BIN" - "$1" <<'PY'
import sys
v=float(sys.argv[1])
s=f"{v:.2f}".rstrip('0').rstrip('.')
print(s.replace('.', 'p'))
PY
}

run_cmd() {
  if [[ "$DRY_RUN" == "true" ]]; then
    echo "[DRY_RUN] $*"
  else
    eval "$*"
  fi
}

if [[ "$REBUILD_ENV" == "true" ]]; then
  run_cmd "bash env/install_wsl_rocm_env.sh"
  run_cmd "bash env/check_env.sh"
fi

mkdir -p "$STAGE3_ROOT" "$XVIEW2_PACK_ROOT" "$OUTPUT_ROOT" "$RESULTS_ROOT" "$LOGS_ROOT"
if [[ "$GENERATE_SYNTH" == "true" && "$SYNTH_MODE" == "two_step" ]]; then
  mkdir -p "$SYNTH_OUTPUT_ROOT"
fi

run_cmd "$PYTHON_BIN scripts/build_stage3_manifests.py build-real --stage2_root '$STAGE2_ROOT' --output_root '$STAGE3_ROOT' --fewshot_levels '$FEWSHOT_LEVELS' --seeds '$TRAIN_SEEDS' --stage2_route '$STAGE2_ROUTE'"

read -r -a LEVELS <<< "$(split_csv "$FEWSHOT_LEVELS")"
read -r -a SEEDS <<< "$(split_csv "$TRAIN_SEEDS")"
read -r -a RATIOS <<< "$(split_csv "$ABLATION_RATIOS")"

if [[ "$GENERATE_SYNTH" == "true" ]]; then
  for level in "${LEVELS[@]}"; do
    ltag="$(level_tag "$level")"
    for seed in "${SEEDS[@]}"; do
      train_manifest="$STAGE3_ROOT/manifests/$ltag/seed_${seed}/train_real.jsonl"
      if [[ "$SYNTH_MODE" == "two_step" ]]; then
        synth_cmd="$PYTHON_BIN scripts/generate_stage2_synth_pair_for_stage3.py --input_manifest '$train_manifest' --stage2_train_root '$STAGE2_ROOT/train' --base_model '$STAGE2_BASE_MODEL' --intact_lora_path '$STAGE2_INTACT_LORA_PATH' --damage_unet_path '$STAGE2_FULL_UNET_PATH' --output_root '$SYNTH_OUTPUT_ROOT' --stage2_route '$STAGE2_ROUTE' --synth_seeds '$SYNTH_SEEDS' --resolution '$STAGE2_SYNTH_RESOLUTION' --intact_prompt '$INTACT_PROMPT' --damage_prompt '$DAMAGE_PROMPT' --sparse_threshold '$SPARSE_THRESHOLD' --min_components '$MIN_COMPONENTS' --max_components '$MAX_COMPONENTS' --min_component_area '$MIN_COMPONENT_AREA' --max_component_area '$MAX_COMPONENT_AREA'"
      else
        synth_cmd="$PYTHON_BIN scripts/generate_stage2_synth_for_stage3.py --input_manifest '$train_manifest' --stage2_train_metadata '$STAGE2_ROOT/train/metadata.jsonl' --stage2_train_root '$STAGE2_ROOT/train' --base_model '$STAGE2_BASE_MODEL' --stage2_full_unet_path '$STAGE2_FULL_UNET_PATH' --output_root '$STAGE3_ROOT/synthetic' --stage2_route '$STAGE2_ROUTE' --synth_seeds '$SYNTH_SEEDS' --resolution '$STAGE2_SYNTH_RESOLUTION'"
      fi
      if [[ "$STAGE2_SYNTH_OVERWRITE" == "true" ]]; then
        synth_cmd+=" --overwrite"
      fi
      run_cmd "$synth_cmd"
    done
  done

  if [[ "$SYNTH_MODE" == "two_step" ]]; then
    SYNTH_INDEX_PATH="$SYNTH_OUTPUT_ROOT/synthetic_index.jsonl"
  else
    SYNTH_INDEX_PATH="$STAGE3_ROOT/synthetic/synthetic_index.jsonl"
  fi

  run_cmd "$PYTHON_BIN scripts/build_stage3_manifests.py build-mixed --output_root '$STAGE3_ROOT' --synthetic_index '$SYNTH_INDEX_PATH' --fewshot_levels '$FEWSHOT_LEVELS' --seeds '$TRAIN_SEEDS' --ratios '$ABLATION_RATIOS' --stage2_route '$STAGE2_ROUTE'"
fi

run_experiment() {
  local exp_id="$1"
  local train_manifest="$2"
  local val_manifest="$3"
  local test_manifest="$4"
  local fewshot_level="$5"
  local seed="$6"
  local setting="$7"
  local synth_ratio="$8"

  local pack_root="$XVIEW2_PACK_ROOT/$exp_id"
  local out_dir="$OUTPUT_ROOT/$exp_id"
  local res_dir="$RESULTS_ROOT/$exp_id"

  if [[ "$SKIP_EXISTING" == "true" && -f "$res_dir/metrics.json" ]]; then
    echo "[SKIP] metrics exists: $res_dir/metrics.json"
    return
  fi

  run_cmd "$PYTHON_BIN scripts/pack_stage3_xview2.py --train_manifest '$train_manifest' --val_manifest '$val_manifest' --test_manifest '$test_manifest' --output_dir '$pack_root' --project_root '$PROJECT_ROOT' --link_mode '$PACK_LINK_MODE' --rebuild"

  local train_cmd="RUN_GROUP='$RUN_GROUP' PYTHON_BIN='$PYTHON_BIN' CONFIG_PATH='$CONFIG_PATH' EXP_ID='$exp_id' TRAIN_DATASET_DIR='$pack_root/train' OUTPUT_DIR='$out_dir' SEED='$seed' MILESTONES='$MILESTONES' MIXED_PRECISION='$MIXED_PRECISION'"
  if [[ -n "$STAGE3_BATCH_SIZE" ]]; then
    train_cmd+=" BATCH_SIZE='$STAGE3_BATCH_SIZE'"
  fi
  if [[ -n "$STAGE3_NUM_WORKERS" ]]; then
    train_cmd+=" NUM_WORKERS='$STAGE3_NUM_WORKERS'"
  fi
  local resolved_init_checkpoint="$INIT_CHECKPOINT"
  if [[ "$INIT_SOURCE" == "xbd_pretrained" ]]; then
    resolved_init_checkpoint="$XBD_PRETRAINED_CHECKPOINT"
  fi
  train_cmd+=" INIT_SOURCE='$INIT_SOURCE'"
  if [[ -n "$resolved_init_checkpoint" ]]; then
    train_cmd+=" INIT_CHECKPOINT='$resolved_init_checkpoint'"
  fi
  train_cmd+=" SKIP_EXISTING=true bash stages/stage3_changeos/sh/train/stage3_changeos_train.sh"
  run_cmd "$train_cmd"

  if [[ "$EVAL_PROTOCOL" == "xview2" ]]; then
    run_cmd "$PYTHON_BIN stages/stage3_changeos/eval_xview2.py --dataset_dir '$pack_root/val' --model_dir '$out_dir' --candidate_steps '$MILESTONES' --split 'val' --inference_mode '$EVAL_INFERENCE_MODE' --output_json '$res_dir/checkpoint_selection.json'"
  else
    run_cmd "$PYTHON_BIN stages/stage3_changeos/eval.py --config_path '$CONFIG_PATH' --dataset_dir '$pack_root/val' --model_dir '$out_dir' --candidate_steps '$MILESTONES' --threshold '$THRESHOLD' --split 'val' --output_json '$res_dir/checkpoint_selection.json'"
  fi

  local best_ckpt
  if [[ "$DRY_RUN" == "true" ]]; then
    local last_milestone
    last_milestone="$(echo "$MILESTONES" | awk -F',' '{gsub(/ /,""); print $NF}')"
    best_ckpt="$out_dir/checkpoint-${last_milestone}.pth"
  else
    best_ckpt="$($PYTHON_BIN - <<PY
import json
from pathlib import Path
p=Path(r'$res_dir/checkpoint_selection.json')
obj=json.loads(p.read_text(encoding='utf-8'))
print(obj['best']['checkpoint'])
PY
)"
  fi

  if [[ "$EVAL_PROTOCOL" == "xview2" ]]; then
    run_cmd "$PYTHON_BIN stages/stage3_changeos/eval_xview2.py --dataset_dir '$pack_root/test' --checkpoint '$best_ckpt' --split 'test' --inference_mode '$EVAL_INFERENCE_MODE' --experiment_id '$exp_id' --fewshot_level '$fewshot_level' --seed '$seed' --setting '$setting' --synth_ratio '$synth_ratio' --output_json '$res_dir/metrics.json'"
  else
    run_cmd "$PYTHON_BIN stages/stage3_changeos/eval.py --config_path '$CONFIG_PATH' --dataset_dir '$pack_root/test' --checkpoint '$best_ckpt' --threshold '$THRESHOLD' --split 'test' --experiment_id '$exp_id' --fewshot_level '$fewshot_level' --seed '$seed' --setting '$setting' --synth_ratio '$synth_ratio' --output_json '$res_dir/metrics.json'"
  fi
}

for level in "${LEVELS[@]}"; do
  ltag="$(level_tag "$level")"
  for seed in "${SEEDS[@]}"; do
    base_root="$STAGE3_ROOT/manifests/$ltag/seed_${seed}"

    run_experiment \
      "${ltag}_seed${seed}_real_only" \
      "$base_root/train_real.jsonl" \
      "$base_root/val_real.jsonl" \
      "$base_root/test_real.jsonl" \
      "$ltag" \
      "$seed" \
      "real_only" \
      "0.0"

    if [[ "$GENERATE_SYNTH" != "true" ]]; then
      continue
    fi

    main_ratio_tag="$(ratio_tag "$MAIN_RATIO")"
    run_experiment \
      "${ltag}_seed${seed}_real_synth_${main_ratio_tag}" \
      "$base_root/train_mix_ratio_${main_ratio_tag}.jsonl" \
      "$base_root/val_real.jsonl" \
      "$base_root/test_real.jsonl" \
      "$ltag" \
      "$seed" \
      "real_synth" \
      "$MAIN_RATIO"

    if [[ "$ltag" == "$ABLATION_LEVEL_TAG" ]]; then
      for ratio in "${RATIOS[@]}"; do
        rtag="$(ratio_tag "$ratio")"
        if [[ "$ratio" == "$MAIN_RATIO" ]]; then
          continue
        fi
        run_experiment \
          "${ltag}_seed${seed}_real_synth_${rtag}" \
          "$base_root/train_mix_ratio_${rtag}.jsonl" \
          "$base_root/val_real.jsonl" \
          "$base_root/test_real.jsonl" \
          "$ltag" \
          "$seed" \
          "real_synth_ablation" \
          "$ratio"
      done
    fi
  done
done

run_cmd "$PYTHON_BIN scripts/summarize_stage3_results.py --results_root '$RESULTS_ROOT' --output_json '$RESULTS_ROOT/summary.json' --output_md '$RESULTS_ROOT/summary.md'"

echo "Stage3 ChangeOS ablation completed. results=$RESULTS_ROOT"
