#!/usr/bin/env bash
# Stage gate for the paper: 1% split B/C x (real-only, real+FLUX), seed 42.
set -euo pipefail

ROOT=/media/csudxy504/zl/xbd_pipeline_v4
PY=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
CFG="$ROOT/configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py"
DATA_ROOT="$ROOT/data_store/stage3/fewshot_split_robust"
RESULTS="$ROOT/logs/fewshot_split_robust_results.csv"
TRAIN_SEEDS="${TRAIN_SEEDS:-42}"
SPLITS="${SPLITS:-splitB splitC}"
ARMS="${ARMS:-real flux}"

cd "$ROOT"
"$PY" scripts/build_fewshot_split_robust.py

gpu_wait() {
  local free_mem
  if ! nvidia-smi -L >/dev/null 2>&1; then
    echo "[error] NVIDIA GPU is not visible to nvidia-smi; training was not started." >&2
    return 2
  fi
  while true; do
    free_mem="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | grep -oE '[0-9]+' | head -n 1)"
    if [[ "${free_mem:-0}" -gt 17000 ]]; then
      echo "[gpu] ${free_mem} MiB free at $(date '+%F %T')"
      return 0
    fi
    echo "[gpu] waiting: ${free_mem:-unknown} MiB free at $(date '+%F %T')"
    sleep 60
  done
}

if [[ ! -f "$RESULTS" ]]; then
  echo "split,arm,train_seed,overall,log_path,model_dir" > "$RESULTS"
fi

result_exists() {
  local split_name="$1" arm="$2" train_seed="$3"
  grep -q "^${split_name},${arm},${train_seed}," "$RESULTS"
}

run_one() {
  local split_name="$1" arm="$2" train_seed="$3"
  local data_tag model_tag model_dir log_path overall run_stamp archive_dir
  if [[ "$arm" == "real" ]]; then
    data_tag="real_${split_name}"
  elif [[ "$arm" == "flux" ]]; then
    data_tag="mix_${split_name}"
  else
    echo "Unknown arm: $arm" >&2
    return 2
  fi

  if result_exists "$split_name" "$arm" "$train_seed"; then
    echo "[skip] ${split_name}/${arm}/seed${train_seed} already recorded"
    return 0
  fi

  gpu_wait
  model_tag="fsr1_${split_name}_${arm}_s${train_seed}"
  model_dir="output/stage3/${model_tag}"
  log_path="logs/${model_tag}.log"
  run_stamp="$(date '+%Y%m%d_%H%M%S')"

  # torchange keys its patch-index cache only by split directory basename
  # (all packs use "train"), so a cache from another dataset is unsafe.
  # Move it to a recoverable archive before every dataset switch.
  shopt -s nullglob
  local index_caches=("$ROOT"/xView2_*_valid_indices_*.npy)
  if (( ${#index_caches[@]} )); then
    archive_dir="$ROOT/output/stage3/index_cache_archive/${model_tag}_${run_stamp}"
    mkdir -p "$archive_dir"
    mv "${index_caches[@]}" "$archive_dir/"
    echo "[cache] archived ${#index_caches[@]} old index cache(s) to ${archive_dir#$ROOT/}"
  fi
  shopt -u nullglob

  # Preserve a failed/incomplete attempt instead of mixing its logs with a retry.
  if [[ -d "$ROOT/$model_dir" ]] && [[ -n "$(find "$ROOT/$model_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    archive_dir="$ROOT/output/stage3/failed_runs/${model_tag}_${run_stamp}"
    mkdir -p "$(dirname "$archive_dir")"
    mv "$ROOT/$model_dir" "$archive_dir"
    echo "[retry] archived incomplete output to ${archive_dir#$ROOT/}"
  fi
  if [[ -f "$ROOT/$log_path" ]]; then
    if [[ -z "${archive_dir:-}" ]] || [[ "$archive_dir" != *"/failed_runs/"* ]]; then
      archive_dir="$ROOT/output/stage3/failed_runs/${model_tag}_${run_stamp}"
      mkdir -p "$archive_dir"
    fi
    mv "$ROOT/$log_path" "$archive_dir/"
  fi
  mkdir -p "$ROOT/$model_dir"

  echo "[run] ${split_name}/${arm}/seed${train_seed} at $(date '+%F %T')"
  "$PY" "$ROOT/stages/stage3_changeos/train.py" \
    --config_path "$CFG" \
    --train_dataset_dir "$DATA_ROOT/$data_tag/train" \
    --val_dataset_dir "$DATA_ROOT/$data_tag/hold" \
    --model_dir "$ROOT/$model_dir" \
    --trainer th_ddp \
    --mixed_precision fp16 \
    --seed "$train_seed" \
    --milestones 30000 \
    --eval_epoch_interval 20 \
    --eval_inference_mode object \
    --init_source imagenet \
    --master_port "$((29950 + RANDOM % 40))" \
    --project_root "$ROOT" \
    > "$ROOT/$log_path" 2>&1

  overall="$(grep -ai 'best scores' "$ROOT/$log_path" | tail -n 1 | grep -aoE '0\.[0-9]+' | head -n 1)"
  if [[ -z "$overall" ]]; then
    echo "[error] No best score found in $log_path" >&2
    return 3
  fi
  echo "${split_name},${arm},${train_seed},${overall},${log_path},${model_dir}" >> "$RESULTS"
  echo "[done] ${split_name}/${arm}/seed${train_seed}: Overall=${overall}"
}

for train_seed in $TRAIN_SEEDS; do
  for split_name in $SPLITS; do
    for arm in $ARMS; do
      run_one "$split_name" "$arm" "$train_seed"
    done
  done
done

"$PY" - "$RESULTS" <<'PY'
import csv
import sys

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
values = {(row["split"], row["arm"], row["train_seed"]): float(row["overall"]) for row in rows}
print("\n1% cross-split stage-gate results")
for seed in sorted({row["train_seed"] for row in rows}):
    for split in ("splitB", "splitC"):
        real = values.get((split, "real", seed))
        flux = values.get((split, "flux", seed))
        if real is not None and flux is not None:
            print(f"  {split}/seed{seed}: real={real:.4f}, +FLUX={flux:.4f}, gain={flux-real:+.4f}")
PY

echo "FEWSHOT-SPLIT-ROBUST-DONE"
