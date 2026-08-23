#!/usr/bin/env bash
# r128 容量实验(排队等CFG完): 融合版从r32重训到LoRA r128(~8ep) -> 生成 -> 下游×2seed -> 对r32(0.305)/NeDS(0.314)。
# 假设: NeDS全参微调 vs 我们r32 LoRA, 0.009 gap 或是容量差; r128更近全参 -> 或补上。
set -uo pipefail
ROOT=/media/csudxy504/zl/xbd_pipeline_v4
ZENV=/media/csudxy504/zl/conda_envs/zimage
IENV=/media/csudxy504/zl/conda_envs/inpainting/bin/python3
DS=/media/csudxy504/zl/DiffSynth-Studio
TGT=$(cat /tmp/flux2_tgt.txt)
FS=$ROOT/data_store/stage3/fewshot/EARTHQUAKE-TURKEY
TEST=$FS/test
CFGF=$ROOT/configs/stage3/changeos_paper_strict_r50_512_bs8_iter30k.py
INIT=$ROOT/weights/changeos/changeos_r50_official_statedict.pth
OUT=$ROOT/models/train/flux2_tier3_r128
RES=$ROOT/logs/rank_results.csv
gpu_wait(){ for i in $(seq 1 900); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null|head -1); [ "${f:-0}" -gt 17000 ] && { echo "[wait] GPU ${f}MiB $(date +%H:%M)"; return; }; sleep 60; done; }
record(){ local L=$3
  local o=$(grep -aA1 "Overall F1, Localization F1, Damage F1" "$L"|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1|cut -d, -f1)
  local dam=$(grep -aA1 "dam f1 per class" "$L"|grep -aoE "0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+, 0\.[0-9]+"|tail -1)
  echo "$1,$2,$o,$(echo $dam|cut -d, -f2),$(echo $dam|cut -d, -f3),$(echo $dam|cut -d, -f4)" >> "$RES"; echo "[rec] $1 seed$2: overall=$o"; }
train_ds(){ gpu_wait; rm -rf output/stage3/mix/$2; rm -f xView2_*_valid_indices_*.npy
  $IENV stages/stage3_changeos/train.py --config_path "$CFGF" --train_dataset_dir "$1" --val_dataset_dir "$TEST" \
    --model_dir output/stage3/mix/$2 --trainer th_ddp --mixed_precision fp16 --seed $3 --milestones 4000 \
    --eval_epoch_interval 10 --eval_inference_mode object --init_checkpoint "$INIT" \
    --master_port $((29700+RANDOM%50)) --project_root "$(pwd)" > logs/mix_$2.log 2>&1; }

# 0) 排队: 等 CFG 扫描完成
echo "[r128] 等 CFG 扫描完成..."
for i in $(seq 1 600); do grep -aq "CFG-SCAN-DONE" $ROOT/logs/cfg_scan_chain.log 2>/dev/null && break; sleep 60; done
echo "[r128] CFG 完成, 开始 r128 重训 $(date +%H:%M)"

# 1) 重训融合版 r128(fresh, 8ep, fp8)
cd $DS; gpu_wait; rm -rf "$OUT"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $ZENV/bin/accelerate launch --num_processes 1 --num_machines 1 --mixed_precision bf16 --dynamo_backend no \
  examples/flux2/model_training/train.py \
  --dataset_base_path $ROOT/data_store/flux2_tier3 --dataset_metadata_path $ROOT/data_store/flux2_tier3/metadata_tier3.csv \
  --data_file_keys "image,edit_image" --extra_inputs "edit_image" --max_pixels 262144 --dataset_repeat 1 \
  --model_id_with_origin_paths "black-forest-labs/FLUX.2-klein-4B:text_encoder/*.safetensors,black-forest-labs/FLUX.2-klein-base-4B:transformer/*.safetensors,black-forest-labs/FLUX.2-klein-4B:vae/diffusion_pytorch_model.safetensors" \
  --tokenizer_path "black-forest-labs/FLUX.2-klein-4B:tokenizer/" \
  --learning_rate 1e-4 --num_epochs 8 --remove_prefix_in_ckpt "pipe.dit." \
  --output_path $OUT --lora_base_model "dit" --lora_target_modules "$TGT" --lora_rank 128 \
  --fp8_models "dit" --use_gradient_checkpointing --save_steps 2000 --find_unused_parameters --dataset_num_workers 4 \
  > $ROOT/logs/flux2_r128_train.log 2>&1
echo "[r128] 重训完成 $(date +%H:%M)"

# 2) 用 ~24k 步 checkpoint(对齐 r32 峰值点)生成融合合成
CK=$(ls $OUT/step-24000.safetensors 2>/dev/null || ls $OUT/step-2[0-6]000.safetensors 2>/dev/null | tail -1)
[ -f "$CK" ] || { echo "[r128] 缺 checkpoint, 终止"; exit 1; }
SYN=$FS/synth_flux_r128; MIX=$FS/_mix_r128
cd $DS; gpu_wait; echo "[r128] 生成 (用 $CK) $(date +%H:%M)"
$ZENV/bin/python $ROOT/scripts/build_fused_synth.py "$CK" "$SYN" 2>&1 | grep -aE "FUSED-SYNTH-DONE|loaded|/120"
cd $ROOT
rm -rf "$MIX"; mkdir -p "$MIX/images" "$MIX/targets"
cp $FS/source_real/images/* "$MIX/images/"; cp $FS/source_real/targets/* "$MIX/targets/"
cp $SYN/images/* "$MIX/images/"; cp $SYN/targets/* "$MIX/targets/"

# 3) 下游 ×2 seed
[ -f "$RES" ] || echo "version,seed,overall,minor,major,destroyed" > "$RES"
grep -q "^r32," "$RES" || grep "^24390," logs/fused_trend_results.csv 2>/dev/null | sed 's/^24390,/r32,/' >> "$RES"
for s in 42 43; do train_ds "$MIX" "r128_s${s}" $s; record r128 $s logs/mix_r128_s${s}.log; done

echo ""; echo "===== rank 容量对比(overall F1, NeDS锚0.314)====="
$ZENV/bin/python - <<PY
import csv,statistics as st
rows=list(csv.DictReader(open("$RES")))
for v in ["r32","r128"]:
    x=[float(r["overall"]) for r in rows if r["version"]==v]
    if x: print(f"  {v}: overall {st.mean(x):.4f}"+(f"±{st.pstdev(x):.4f}(n={len(x)})" if len(x)>1 else f"(n=1)"))
print("  判读: r128明显>r32(超σ)且逼近0.314 -> 容量是瓶颈, 值得r128路线; 否则容量非瓶颈, 以r32定稿")
PY
echo "R128-DONE"
