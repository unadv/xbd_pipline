#!/usr/bin/env bash
# P2 gate: split B/C, fixed 89 real + fixed 89 NeDS, train seed 42.
set -euo pipefail

ROOT=/media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG="$ROOT/configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py"
DATA_ROOT="$ROOT/data_store/stage3/fewshot_neds_split_robust"
RESULTS="$ROOT/logs/fewshot_neds_split_results.csv"
TRAIN_SEEDS="${TRAIN_SEEDS:-42}"
SPLITS="${SPLITS:-splitB splitC}"

cd "$ROOT"
"$PY" scripts/build_fewshot_neds_split_robust.py

gpu_wait() {
  local free_mem
  nvidia-smi -L >/dev/null 2>&1 || {
    echo "[error] NVIDIA GPU is unavailable; training not started." >&2
    return 2
  }
  while true; do
    free_mem="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | grep -oE '[0-9]+' | head -n 1)"
    if [[ "${free_mem:-0}" -gt 17000 ]]; then
      echo "[gpu] ${free_mem} MiB free at $(date '+%F %T')"
      return
    fi
    sleep 60
  done
}

[[ -f "$RESULTS" ]] || echo "split,arm,train_seed,overall,log_path,model_dir" > "$RESULTS"

for train_seed in $TRAIN_SEEDS; do
  for split_name in $SPLITS; do
    if grep -q "^${split_name},neds,${train_seed}," "$RESULTS"; then
      echo "[skip] ${split_name}/neds/seed${train_seed} already recorded"
      continue
    fi
    gpu_wait
    model_tag="fsr1_${split_name}_neds_s${train_seed}"
    model_dir="$ROOT/output/stage3/$model_tag"
    log_path="$ROOT/logs/$model_tag.log"
    stamp="$(date '+%Y%m%d_%H%M%S')"

    shopt -s nullglob
    caches=("$ROOT"/xView2_*_valid_indices_*.npy)
    if (( ${#caches[@]} )); then
      archive="$ROOT/output/stage3/index_cache_archive/${model_tag}_${stamp}"
      mkdir -p "$archive"
      mv "${caches[@]}" "$archive/"
    fi
    shopt -u nullglob
    if [[ -d "$model_dir" ]] && [[ -n "$(find "$model_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
      archive="$ROOT/output/stage3/failed_runs/${model_tag}_${stamp}"
      mkdir -p "$(dirname "$archive")"
      mv "$model_dir" "$archive"
      [[ ! -f "$log_path" ]] || mv "$log_path" "$archive/"
    fi
    mkdir -p "$model_dir"

    echo "[run] ${split_name}/neds/seed${train_seed} at $(date '+%F %T')"
    "$PY" stages/stage3_changeos/train.py \
      --config_path "$CFG" \
      --train_dataset_dir "$DATA_ROOT/neds_${split_name}/train" \
      --val_dataset_dir "$DATA_ROOT/neds_${split_name}/hold" \
      --model_dir "$model_dir" \
      --trainer th_ddp --mixed_precision fp16 --seed "$train_seed" \
      --milestones 30000 --eval_epoch_interval 20 --eval_inference_mode object \
      --init_source imagenet --master_port "$((29900 + RANDOM % 40))" --project_root "$ROOT" \
      > "$log_path" 2>&1
    overall="$(grep -ai 'best scores' "$log_path" | tail -n 1 | grep -aoE '0\.[0-9]+' | head -n 1)"
    [[ -n "$overall" ]] || { echo "[error] No best score in $log_path" >&2; exit 3; }
    echo "${split_name},neds,${train_seed},${overall},logs/${model_tag}.log,output/stage3/${model_tag}" >> "$RESULTS"
    echo "[done] ${split_name}/neds/seed${train_seed}: Overall=${overall}"
  done
done

echo "FEWSHOT-NEDS-SPLIT-DONE"
