# 单次实验报告入口

更新时间：2026-05-24

本目录只放单次实验的结果报告。每份报告应能独立回答：

```text
这个实验为什么跑？
用了什么数据和 config？
训练是否完成？
评估样本数是多少？
主要指标、收敛曲线和可视化在哪里？
结论是什么？
下一步是什么？
```

## 当前报告状态

| Run | Status | Report |
| --- | --- | --- |
| `stage3_changeos_600_real_vs_synth_20260527` | done, 600-shot real-only vs real+synth | [stage3_changeos_600_real_vs_synth_20260527.md](stage3_changeos_600_real_vs_synth_20260527.md) |
| `stage3_xbd_current_real_smoke_200train_5epoch` | done, real-only smoke baseline | [stage3_xbd_current_real_smoke_200train_5epoch.md](stage3_xbd_current_real_smoke_200train_5epoch.md) |
| `lora_stage1_mix_rank32_balanced2500_24000steps_rerun` | done, val1000 full metrics | [lora_stage1_mix_rank32_rerun_val1000_fullmetrics.md](lora_stage1_mix_rank32_rerun_val1000_fullmetrics.md) |
| `lora_stage1_rank32_vs_rank64_val1000` | done, comparison | [lora_stage1_rank32_vs_rank64_val1000_comparison.md](lora_stage1_rank32_vs_rank64_val1000_comparison.md) |
| `lora_stage1_mix_rank32_balanced2500_24000steps` | archived, val300 / early report | [lora_stage1_mix_rank32_balanced2500_24000steps.md](lora_stage1_mix_rank32_balanced2500_24000steps.md) |
| `lora_stage1_mix_rank64_balanced2500_24000steps` | done, val1000 full metrics | [lora_stage1_mix_rank64_val1000_fullmetrics.md](lora_stage1_mix_rank64_val1000_fullmetrics.md) |

## 相关输出目录

```text
output/stage2/pretrain/lora_rank_sweep/
results/evaluation/
docs/assets/
```

## 当前主结论

rank32 和 rank64 的主评估均使用 `metadata.jsonl` 的 val split 抽取 1000 张样本，并补齐 LPIPS、FID、KID、CMMD。两者综合最优点均为 `checkpoint-20000`。rank64 在 LPIPS/FID 上略有优势，但没有全面超过 rank32；当前推荐使用 `rank32 checkpoint-20000` 作为 Stage1 主结果。
