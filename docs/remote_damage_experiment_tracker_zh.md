# 遥感建筑损毁生成实验维护文档

更新时间：2026-05-21

## 1. 当前设备

```text
项目目录：E:\xbd_pipeline_v4 (2)\xbd_pipeline_v4
GPU：NVIDIA GeForce RTX 4080 SUPER，约 16GB 显存
推荐训练：batch_size=1, gradient_accumulation_steps=4, mixed_precision=fp16
```

## 2. 当前技术路线

```text
Stage1: 多源遥感建筑区域 inpainting 预训练
Stage2: xBD 灾损建筑区域 inpainting 微调
Stage3: 合成数据增强下游损毁/变化检测验证
```

一阶段学习遥感建筑区域生成先验，二阶段学习 xBD 灾损变化，三阶段证明合成数据是否有下游价值。

## 3. 当前数据状态

已可用：

- `data_store/stage1/processed/spacenet2_inpaint`：8518 samples。
- `data_store/stage1/processed/inria_512_inpaint`：10678 samples。
- `data_store/stage1/processed/stage1_building_mix`：24756 samples；另有 balanced2500 metadata，共 7500 samples。
- `data_store/stage2/processed/xbd_by_damage_all_levels`：6533 masks/samples。
- `data_store/stage2/raw/xbd_train`
- `data_store/stage2/raw/xbd_hold`
- `data_store/stage2/raw/xbd_tier3`
- `data_store/stage2/raw/xbd_test`
- `data_store/stage3/raw/whu_cdc_dataset`：WHU-CD/CDC 双时相变化检测数据，A/B/label，train/val/test=5947/743/744。

下载中：

- `data_store/stage1/raw/whu_building`：WHU building segmentation raw 已解压，待构建 inpainting metadata。
- `data_store/stage1/raw/inria`
- `data_store/stage1/raw/zanzibar_open_cities`

## 4. 当前关键 configs

Stage1:

- `configs/stage2/pretrain/spacenet2_full_unet_pretrain_3000steps.yaml`
- `configs/stage2/pretrain/spacenet2_full_unet_pretrain_resume_6000steps.yaml`
- `configs/stage2/pretrain/spacenet2_full_unet_pretrain_resume_9000steps.yaml`
- `configs/stage2/pretrain/stage1_multisource_metadata_local.yaml`

Stage2:

- `configs/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_smoke_200steps.yaml`
- `configs/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_empty_prompt_8000steps.yaml`
- `configs/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_empty_prompt_resume_10000steps.yaml`

Evaluation:

- `configs/evaluation/spacenet2_val414_checkpoint_sweep.yaml`
- `configs/evaluation/xbd_empty_prompt_hold300_checkpoint_sweep_v2.yaml`

## 5. 已完成判断

- SpaceNet2 full UNet 一阶段训练相比 base SD inpainting 有收益。
- xBD empty prompt 二阶段能跑通，但损毁等级控制不足。
- rank8 LoRA 历史 baseline 不适合作为主结论。
- 多源 Stage1 和 damage 条件控制是下一轮最重要的实验。

## 6. 下一步

1. 上传/同步 `stage1_building_mix` 和 base inpainting 权重到超算。
2. 做 balanced2500 多源 Stage1 full UNet 快速训练。
3. 做 full mix 多源 Stage1 full UNet 训练和 checkpoint sweep。
4. 做 Stage2 damage condition 对照：empty prompt、短文本类别、damage id。
5. 做下游 real-only / synthetic-only / real+synthetic / few-shot 验证。

## 7. 操作记录

### 2026-05-21

- 清理并阶段化 `data_store`。
- 删除无用小样本可视化目录。
- 启动 WHU、INRIA、Zanzibar 后台下载。
- Zanzibar 首次下载因网络 incomplete read 中断，已给 `scripts/download_open_cities_region.py` 增加重试和 `.part` 断点续传，并重新启动 `zanzibar_retry` 下载日志。
- 整理 `docs`：历史长文归档到 `docs/archive/2026-05-experiment-notes/`，B3-CDG PDF 移到 `docs/papers/`。
- 重写当前文档入口：`docs/index.md`、`docs/CURRENT_EXPERIMENT_SUMMARY_zh.md`、`docs/data_contracts.md`、`docs/remote_damage_experiment_tracker_zh.md`。
- 解压 `data_store/whu_CDC_dataset.7z` 到 `data_store/stage3/raw/whu_cdc_dataset`。该数据是 WHU-CD/CDC 变化检测数据，不作为 Stage1 WHU building footprint 输入。
- 解压 `data_store/stage1/raw/whu_building/WHU building dataset.zip`，得到 WHU building segmentation 的 `train/val/test/image|label` 原始数据，并更新本地多源 metadata 配置。
- 构建 `data_store/stage1/processed/stage1_building_mix`：SpaceNet2=7923、INRIA=10678、WHU=6155，总计 24756 samples；生成 `metadata_balanced2500.jsonl` 作为每源 2500 的均衡子集。
