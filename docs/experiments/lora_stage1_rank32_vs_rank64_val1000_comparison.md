# Stage1 LoRA Rank32 vs Rank64 对比报告（val1000）

更新日期：2026-05-25

本报告对比 Stage1 多源遥感建筑 inpainting 预训练中 LoRA rank32 与 rank64 的结果。两组实验均使用相同训练数据、相同训练步数、相同 batch 设置，并在同一套 val1000 样本上评估。

## 1. 对比设置

| 项目 | Rank32 | Rank64 |
| --- | --- | --- |
| train metadata | `metadata_balanced2500.jsonl` | `metadata_balanced2500.jsonl` |
| eval metadata | `metadata.jsonl` val1000 | `metadata.jsonl` val1000 |
| base model | `weights/base/stable-diffusion-inpainting` | `weights/base/stable-diffusion-inpainting` |
| LoRA rank | 32 | 64 |
| batch size | 1 | 1 |
| gradient accumulation | 4 | 4 |
| effective batch | 4 samples / step | 4 samples / step |
| max train steps | 24000 | 24000 |
| checkpoint interval | 2000 | 2000 |
| main selected checkpoint | `checkpoint-20000` | `checkpoint-20000` |

两组实验综合最优点都出现在 `checkpoint-20000`，因此下表使用该 checkpoint 做主对比。`final` 不作为主结果，因为 rank32 和 rank64 都没有在 final 上表现出稳定收益。

## 2. 指标收敛曲线对比

![rank32 rank64 metric overlay](../assets/stage1_lora_rank32_vs_rank64_val1000/rank32_rank64_metric_overlay.png)

曲线可以看到：rank64 并没有在训练后段形成明显领先，20000 step 后也存在轻微波动。两者的主指标非常接近。

## 3. checkpoint-20000 主指标对比

| 指标 | 趋势 | Rank32 | Rank64 | 判断 |
| --- | --- | ---: | ---: | --- |
| mask PSNR | 越高越好 | **15.6388** | 15.6351 | rank32 略好 |
| mask SSIM | 越高越好 | **0.8346** | 0.8338 | rank32 略好 |
| mask L1 | 越低越好 | 0.1439 | **0.1435** | rank64 略好 |
| mask LPIPS | 越低越好 | 0.1543 | **0.1533** | rank64 略好 |
| crop PSNR | 越高越好 | **23.0102** | 23.0064 | rank32 略好 |
| crop SSIM | 越高越好 | **0.8383** | 0.8379 | rank32 略好 |
| crop LPIPS | 越低越好 | 0.1383 | **0.1378** | rank64 略好 |
| crop FID | 越低越好 | 25.5169 | **25.1690** | rank64 更好 |
| crop KID | 越低越好 | **0.000925** | 0.001060 | rank32 更好 |
| crop CMMD | 越低越好 | **0.001540** | 0.001702 | rank32 更好 |

## 4. 各自最佳指标位置

| 指标 | Rank32 最优 checkpoint | Rank64 最优 checkpoint |
| --- | --- | --- |
| mask PSNR | 20000 | 20000 |
| mask SSIM | 20000 | 18000 |
| mask L1 | 20000 | 20000 |
| mask LPIPS | 20000 | 22000 |
| crop PSNR | 20000 | 20000 |
| crop SSIM | 20000 | 18000 |
| crop LPIPS | 20000 | 20000 |
| crop FID | 24000 | 16000 |
| crop KID | 20000 | 16000 |
| crop CMMD | 20000 | 22000 |

rank32 的最优指标更集中，10 个主指标中有 9 个集中在 `checkpoint-20000`。rank64 的最优点分散在 16000、18000、20000、22000，说明 rank64 的指标波动更明显。

## 5. 可视化对比

以下图像均使用同一批 val 样本，并固定 `checkpoint-20000`。每一行从左到右为：

```text
condition | mask | rank32 generated | rank64 generated | target
```

### SpaceNet2

![spacenet2 rank32 rank64 comparison](../assets/stage1_lora_rank32_vs_rank64_val1000/visuals_checkpoint20000/spacenet2_rank32_rank64_8samples.png)

### INRIA

![inria rank32 rank64 comparison](../assets/stage1_lora_rank32_vs_rank64_val1000/visuals_checkpoint20000/inria_rank32_rank64_8samples.png)

### WHU Building

![whu rank32 rank64 comparison](../assets/stage1_lora_rank32_vs_rank64_val1000/visuals_checkpoint20000/whu_rank32_rank64_8samples.png)

## 6. 阶段性结论

1. rank64 没有明显全面超过 rank32。它在 mask/crop LPIPS 和 crop FID 上略好，但 PSNR、SSIM、KID、CMMD 没有形成优势。
2. rank32 的最佳点更稳定，主指标集中在 `checkpoint-20000`；rank64 的最优指标分散，说明更大的 rank 没有带来更稳定的收敛。
3. 从论文实验角度，rank64 可以作为消融实验说明：增加 LoRA 容量后，Stage1 建筑补全先验没有显著提升。
4. 当前建议 Stage1 主结果使用 `rank32 checkpoint-20000`；后续算力优先投入 Stage2 xBD damage prompt / damage id，而不是继续扩大 Stage1 rank。

## 7. 输出索引

| 类型 | 路径 |
| --- | --- |
| rank32 报告 | `docs/experiments/lora_stage1_mix_rank32_rerun_val1000_fullmetrics.md` |
| rank64 报告 | `docs/experiments/lora_stage1_mix_rank64_val1000_fullmetrics.md` |
| 对比图表 | `docs/assets/stage1_lora_rank32_vs_rank64_val1000/` |
| rank32 metrics CSV | `docs/assets/stage1_lora_rank32_rerun_val1000_fullmetrics/metric_convergence_points.csv` |
| rank64 metrics CSV | `docs/assets/stage1_lora_rank64_val1000_fullmetrics/metric_convergence_points.csv` |
