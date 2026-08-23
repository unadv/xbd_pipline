#!/usr/bin/env bash
set -uo pipefail
cd /media/csudxy504/zl/xbd_pipeline_v4
FS=data_store/stage3/fewshot/PAKISTAN-FLOODING
# 1) 等 FLUX synth 完成
for i in $(seq 1 40); do
  grep -aq "DONE synth_flux" logs/pakistan_fluxsynth.log 2>/dev/null && break
  grep -aqE "Traceback|OutOfMemory" logs/pakistan_fluxsynth.log 2>/dev/null && { echo "SYNTH-ERR"; exit 1; }
  sleep 120
done
echo "[$(date +%H:%M)] synth_flux 完成: $(ls $FS/synth_flux/images/*_post_disaster.png|wc -l)/120"
# 2) 建混合 cell
for pair in "synth_neds:_mix_neds" "synth_flux:_mix_flux"; do
  synth=${pair%%:*}; mix=${pair##*:}
  rm -rf $FS/$mix; mkdir -p $FS/$mix/images $FS/$mix/targets
  for sub in images targets; do
    for f in $FS/source_real/$sub/* $FS/$synth/$sub/*; do
      [ -e "$f" ] && ln -sf "$(readlink -f "$f")" "$FS/$mix/$sub/$(basename "$f")"
    done
  done
  echo "$mix: $(ls $FS/$mix/images/*_pre_disaster.png|wc -l) 张"
done
# 3) 跑混源对比
bash scripts/run_pakistan_mixed.sh
