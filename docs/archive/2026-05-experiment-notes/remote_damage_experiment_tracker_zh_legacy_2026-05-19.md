# 遥感建筑损毁生成实验维护文档

更新日期：2026-05-18

本文档是项目入口和实验看板，只记录当前路线、数据状态、实验结论和下一步任务。详细实验过程分别放在：

- [[technical_route_remote_damage_inpainting_zh|技术路线详细说明]]
- [[meeting_technical_route_0518_zh|2026-05-18 汇报版技术路线梳理]]
- [[spacenet2_stage1_training_summary_zh|SpaceNet2 第一阶段训练总结]]
- [[xbd_empty_prompt_finetune_summary_zh|xBD 空文本灾损微调总结]]
- [[remote_building_dataset_survey_zh|遥感建筑数据集调研与接入计划]]
- [[data_contracts|数据格式契约]]

## 1. 项目目标

目标是在遥感灾害场景中，给定条件图像和建筑区域 mask，用 diffusion inpainting 生成建筑区域的合理灾后外观，并验证这种生成/修复能力是否能服务于后续灾损识别或变化检测。

当前任务不是开放 text-to-image，也不把自然语言 prompt 作为核心变量。核心条件应当是：

```text
condition image + mask + 有限 damage/category id
```

两阶段主线：

| 阶段 | 数据 | 输入/目标 | 目的 |
| --- | --- | --- | --- |
| 第一阶段：遥感建筑域预训练 | SpaceNet2、WHU、INRIA、Zanzibar 等建筑 mask 数据 | `condition=原图`，`target=原图`，`mask=建筑 footprint/roof` | 让 inpainting UNet 先适应遥感建筑纹理、屋顶边界和街区结构 |
| 第二阶段：灾损修复微调 | xBD、EBD、BRIGHT 等灾前/灾后数据 | `condition=灾前图`，`target=灾后图`，`mask=损毁建筑区域` | 学习建筑损毁外观和多等级灾损修复 |

当前不把独立“建筑前后变化生成”作为主线。LEVIR-CD、WHU-CD 可作为后续增强或对照，但优先级低于扩大第一阶段建筑数据和接入灾损数据。

## 2. 实验约定

| 约定 | 内容 |
| --- | --- |
| 配置入口 | 后续实验统一从 `configs/` 启动 |
| 数据格式 | 训练样本统一为 `condition_image`、`target_image`、`mask`、`prompt`、`dataset/split` 等字段 |
| prompt 策略 | 当前 xBD baseline 用空文本；后续只把 prompt 作为固定模板或对照，不作为主贡献 |
| 条件控制 | 后续优先探索 `damage_id/category_id` 这类有限编号条件 |
| 评价方式 | 正式评价必须包含 mask、mask-centered crop、global、pre baseline、damage level 分组 |
| 文档维护 | 主文档只维护看板；细节写入对应阶段总结或技术路线文档 |

## 3. 当前设备与存储

| 项目 | 当前情况 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3090，24GB |
| CPU/内存 | 48 线程，约 125GiB RAM，46GiB swap |
| 项目目录 | `/media/csudxy504/zl/xbd_pipeline_v3` |
| 项目盘 | `/media/csudxy504/zl`，约 273G 可用 |
| 外置数据盘 | `/media/csudxy504/EXTERNAL_USB`，不再作为当前下载盘 |
| `/home` | 约 2.2G 可用，不再放大数据或模型 |

训练判断：

| 方式 | 当前可行性 | 用途 |
| --- | --- | --- |
| LoRA rank8/32/64/128 | 可行 | 快速消融和容量对照 |
| full UNet fine-tuning | 可行 | 当前主实验，用来建立上限 baseline |
| 全 pipeline 全参 | 暂不建议 | 单卡 3090 显存和时间成本高，先不作为主线 |

## 4. 数据集状态

### 4.1 已接入数据

| 数据集 | 路径 | 当前状态 | 用途 |
| --- | --- | --- | --- |
| SpaceNet2 | `data_store/stage1/processed/spacenet2_inpaint` | 8518 个有效样本，train/val=8104/414 | 第一阶段建筑域预训练 |
| INRIA 512 building inpaint | `data_store/stage1/processed/inria_512_inpaint` | 10678 个有效 patch，train/val=10143/535；过滤空/小 mask patch 3902 个 | 第一阶段建筑域预训练 |
| xBD by-damage | `data_store/stage2/processed/xbd_by_damage_all_levels` | total=6533，train=2670，hold=928，tier3=2935 | 第二阶段灾损微调 |
| xBD 原始数据 | `data_store/stage2/raw/xbd_train`、`data_store/stage2/raw/xbd_hold`、`data_store/stage2/raw/xbd_tier3`、`data_store/stage2/raw/xbd_test` | 已在本机 | 构建灾损修复 metadata 和最终评估 |

### 4.2 原始数据下载状态

下载根目录：

```text
/media/csudxy504/zl/stage1_building_raw
data_store/external/stage1_building/raw_downloads -> /media/csudxy504/zl/stage1_building_raw
```

说明：2026-05-18 13:55 之后不再使用外置盘下载。已将外置盘上约 19.2GB 的部分下载数据复制到本机项目盘，并从本机盘继续断点续传。

截至 2026-05-19 14:06 的快照：当前无后台下载服务运行，已下载数据可支持下一步 metadata 构建和训练准备。

| 数据集 | 当前占用 | 状态 | 后续动作 |
| --- | ---: | --- | --- |
| WHU Building | 约 5.0G，49135 files | Hugging Face snapshot 已补齐；train image/mask=5732/5732，val=1228/1228，test=1228/1228，缺失 mask=0 | 开始构建 WHU 512 inpaint metadata |
| INRIA Aerial | 约 26G，1630 files | 18:57 snapshot 正常完成；21:36 已裁成 10678 个 512 patch，并过滤 3902 个空/小 mask patch | 后续纳入第一阶段混合数据集 |
| Zanzibar/Open Cities | 约 16G，53 files | `train_tier_1/znz` 26 item links 已下载完；后续 `train_tier_2/znz` 返回 404，错误重启已停止 | 先按 `train_tier_1` 接入；正式训练用 rasterio/GDAL 做 COG/GeoJSON 精确切片 |
| Massachusetts Buildings | 0 | Toronto 原始源 403，暂时搁置 | 后续找镜像源或替代数据 |

### 4.3 data_store 组织结构

已新增阶段化入口，后续新实验优先引用这些路径；原来的 `full/`、`train/`、`hold/`、`tier3/`、`test/`、`external/` 保留为兼容旧配置的真实存储位置。

| 阶段 | 入口 | 内容 |
| --- | --- | --- |
| 第一阶段 raw | `data_store/stage1/raw/` | SpaceNet2、WHU、INRIA、Zanzibar/Open Cities 原始数据软链接 |
| 第一阶段 processed | `data_store/stage1/processed/` | SpaceNet2 inpaint、INRIA 512 inpaint 等可训练 metadata 数据集 |
| 第一阶段 previews | `data_store/stage1/previews/` | smoke test 和 preview 数据 |
| 第二阶段 raw | `data_store/stage2/raw/` | xBD train/hold/tier3/test 原始 split |
| 第二阶段 processed | `data_store/stage2/processed/` | xBD by-damage 可训练 metadata 数据集 |

当前新入口校验：

| 路径 | 样本数 |
| --- | ---: |
| `data_store/stage1/processed/spacenet2_inpaint/metadata.jsonl` | 8518 |
| `data_store/stage1/processed/inria_512_inpaint/metadata.jsonl` | 10678 |
| `data_store/stage2/processed/xbd_by_damage_all_levels/metadata.jsonl` | 6533 |

第一阶段候选数据的优先级：

| 优先级 | 数据集 | 理由 |
| --- | --- | --- |
| P0 | SpaceNet2、WHU、INRIA、Zanzibar | 已有接入依据，与 B3-CDG 相关，适合建筑 mask 预训练 |
| P1 | AIRS、Massachusetts | 适合补充屋顶/建筑纹理，但下载源和许可需要再确认 |
| P2 | xBD 灾前图 + building mask | 可补第一阶段数据，但主要价值仍在第二阶段灾损微调 |

## 5. 已完成实验

| 实验 | 配置/输出 | 关键结果 | 当前结论 |
| --- | --- | --- | --- |
| xBD rank8 LoRA full-image baseline | `output/stage2/stage2_by_damage_empty_prompt_rank_ablation/rank8` | 10000 steps，约 11h43m；12 张评价中未稳定优于 pre baseline | 跑通流程，但 mask 太小、rank8 不能作为主结论 |
| SpaceNet2 smoke full UNet | `configs/stage2/pretrain/spacenet2_smoke_full_unet_100steps.yaml` | 100 steps 跑通训练、保存、评价 | 单卡 3090 可跑 full UNet |
| SpaceNet2 full UNet 0-9000 | `output/stage2/pretrain/spacenet2_full_unet_pretrain_3000steps` | val414 上 base+1000-9000 共 10 点；7000step 多数指标最好 | SpaceNet2 有遥感域适配收益，但单数据集规模不够 |
| xBD smoke full UNet 200 | `configs/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_smoke_200steps.yaml` | 从 SpaceNet2-7000 初始化，训练/保存/评价链路正常 | 只证明链路，不证明效果 |
| xBD 空文本 full UNet 10000 | `output/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_empty_prompt_8000steps` | hold300 十点评估；8000step mask 指标最好，FID/CMMD 改进不明显 | 空文本 + 小数据 + 小 mask 的训练信号有限 |
| 评价框架 v2 | `scripts/eval_inpaint_outputs.py`、`scripts/run_xbd_checkpoint_sweep.py` | 已支持 mask-centered crop、pre baseline、damage level 分组、mask 面积分桶 | 后续正式实验使用 v2 或其升级版 |

## 6. 当前关键判断

| 问题 | 当前判断 |
| --- | --- |
| 为什么不继续只跑 xBD 空文本？ | xBD 样本少、mask 小、条件弱，继续硬跑收益有限 |
| 为什么先扩第一阶段数据？ | 当前 inpainting 权重不是遥感域，模型需要先学足够的遥感建筑纹理和屋顶结构 |
| 100000 steps 是否合理？ | 取决于扩充后的样本量。若有效 batch=4，8 万训练样本跑 5 epoch 约等于 10 万 steps |
| 是否需要文本 prompt？ | 不是核心。当前任务条件有限，优先用 mask 和 damage/category id 控制 |
| 评价看什么？ | mask 和 mask-centered crop 是主指标；global FID/CMMD 只作辅助，因为全图背景会稀释生成区域变化 |

## 7. 当前 To Do

| 优先级 | 任务 | 产物 | 状态 |
| --- | --- | --- | --- |
| P0 | 恢复并完成 WHU/INRIA/Zanzibar 下载 | 完整 raw 数据 | DONE：WHU/INRIA 可用数据已完成；Zanzibar train_tier_1 已完成 |
| P0 | 为 WHU/INRIA/Zanzibar 写/跑 metadata 转换 | 统一 `stage1_building_*` metadata | DOING：INRIA 已完成 10678 patch；WHU preview 已完成；Zanzibar 待 geospatial window extraction |
| P0 | 构建第一阶段混合建筑数据集 | `stage1_building_mix`，样本统计，可视化检查 | TODO |
| P0 | 第一阶段大数据 full UNet 训练 | 5/10/20 epoch checkpoints、loss 和 val 曲线 | TODO |
| P1 | xBD 全 checkpoint 重跑评价框架 v2 | 1000-10000 每点 v2 指标和图 | TODO |
| P1 | 接入 EBD/BRIGHT | 灾损修复 metadata，样本统计 | TODO |
| P1 | 设计 damage/category id 条件 | 条件编码方案和对照实验 config | TODO |
| P2 | LoRA rank/full UNet 消融 | rank8/32/64/128/full 对照表 | TODO |
| P2 | 指标有效性分析 | mask/crop/global 指标相关性和可视化对照 | TODO |

## 8. 时间节点

目标：在 2026-06-15 前完成一轮可汇报的完整实验闭环，包括多源建筑数据接入、第一阶段遥感建筑域训练、xBD 灾损微调、评价指标与可视化、阶段总结文档。

| 时间 | 优先级 | 任务 | 产物 | 判断标准 |
| --- | --- | --- | --- | --- |
| 2026-05-18 至 2026-05-20 | P0 | 完成 WHU/INRIA/Zanzibar 可用数据下载与基础完整性检查 | raw 数据目录、下载日志、初步样本统计 | 每个数据源至少形成可训练子集；失败项有记录 |
| 2026-05-20 至 2026-05-24 | P0 | 构建第一阶段多源建筑 inpainting metadata，并做数据校验 | `stage1_building_mix` metadata、分源统计、可视化 contact sheet | image/mask 对齐；mask 面积分布合理；异常样本被过滤 |
| 2026-05-24 至 2026-05-27 | P0 | 接入新增内容并做 smoke test | 新增数据源/类别条件 config、metadata preview、20 张可视化 | 新增数据或条件能从 configs 跑通训练和评价链路 |
| 2026-05-27 至 2026-06-07 | P0 | 第一阶段多源建筑 full UNet 长训练 | 5/10/20 epoch 或等价 step checkpoints、train loss、val 指标 | 至少 10 个 checkpoint 点；val mask/crop 指标有趋势；固定样本可视化改善 |
| 2026-06-07 至 2026-06-10 | P0 | 第一阶段训练充分性校验与最佳 checkpoint 选择 | 收敛曲线、checkpoint 指标表、20 张可视化对比 | 判断是否进入平台期；选出后续 xBD 微调初始化 checkpoint |
| 2026-06-10 至 2026-06-13 | P1 | xBD 空文本与 damage/category id 微调对照 | xBD 微调 checkpoints、不同条件控制实验表 | 相同 hold 集上比较 pre baseline、空文本、类别控制 |
| 2026-06-13 至 2026-06-14 | P1 | 完整评价框架复跑和结果校验 | mask/crop/global 的 PSNR、SSIM、LPIPS、FID、CMMD；分损毁等级结果 | 主看 mask 和 mask-centered crop；确认指标与可视化是否一致 |
| 2026-06-14 至 2026-06-15 | P0 | 整理阶段总结和汇报材料 | 实验总结文档、关键图表、下一步论文实验计划 | 能说明当前是否收敛、是否学到遥感建筑纹理、灾损微调是否有效 |

风险预案：如果 WHU/INRIA 下载继续受 HuggingFace 限流影响，不把下载作为长时间阻塞项；第一阶段先使用 SpaceNet2、已完成的 Zanzibar `train_tier_1`、已下载的 WHU/INRIA 子集启动训练，后续把新增数据作为增量实验补入。

## 9. configs 索引

| 类型 | 代表配置 |
| --- | --- |
| SpaceNet2 metadata | `configs/stage2/pretrain/spacenet2_building_inpaint_metadata.yaml` |
| INRIA 512 metadata | `configs/stage2/pretrain/stage1_inria_building_inpaint_512.yaml` |
| SpaceNet2 smoke | `configs/stage2/pretrain/spacenet2_smoke_full_unet_100steps.yaml` |
| SpaceNet2 full UNet | `configs/stage2/pretrain/spacenet2_full_unet_pretrain_3000steps.yaml` |
| SpaceNet2 resume | `configs/stage2/pretrain/spacenet2_full_unet_pretrain_resume_6000steps.yaml`、`configs/stage2/pretrain/spacenet2_full_unet_pretrain_resume_9000steps.yaml` |
| xBD smoke | `configs/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_smoke_200steps.yaml` |
| xBD 空文本微调 | `configs/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_empty_prompt_8000steps.yaml`、`configs/stage2/finetune/xbd_by_damage_spacenet7000_full_unet_empty_prompt_resume_10000steps.yaml` |
| SpaceNet2 评价 | `configs/evaluation/spacenet2_val414_checkpoint_sweep.yaml` |
| xBD 评价 | `configs/evaluation/xbd_empty_prompt_hold300_checkpoint_sweep_v2.yaml` |
| 第一阶段多源 metadata preview | `configs/stage2/pretrain/stage1_multisource_metadata_preview.yaml` |

## 10. 文档索引

| 文档 | 用途 |
| --- | --- |
| [[technical_route_remote_damage_inpainting_zh|技术路线详细说明]] | 解释整体方法、已完成工作、待做实验和判断标准 |
| [[spacenet2_stage1_training_summary_zh|SpaceNet2 第一阶段训练总结]] | SpaceNet2 数据组织、训练、指标、可视化和结论 |
| [[xbd_empty_prompt_finetune_summary_zh|xBD 空文本灾损微调总结]] | xBD 微调数据、训练设置、hold300 指标和可视化 |
| [[remote_building_dataset_survey_zh|遥感建筑数据集调研与接入计划]] | 第一阶段和第二阶段候选数据集、B3-CDG 关系 |
| [[data_contracts|数据格式契约]] | metadata 字段和数据组织约定 |
| [[paper_draft_outline_zh|论文初稿目录]] | 后续论文写作结构 |

## 11. 最新操作记录

### 2026-05-18：下午汇报技术路线 PPT

| 项目 | 内容 |
| --- | --- |
| 新增汇报版 MD | `docs/meeting_technical_route_0518_zh.md` |
| 新增 PPT 生成脚本 | `scripts/generate_technical_route_ppt_0518.py` |
| PPT 输出 | `/home/csudxy504/下载/遥感建筑损毁Inpainting技术路线汇报_0518.pptx` |
| PDF 备用版 | `/home/csudxy504/下载/遥感建筑损毁Inpainting技术路线汇报_0518.pdf` |
| 页数/大小 | 30 页；PPT 约 18.3MB，PDF 约 4.9MB |
| PPT 结构 | 任务定义、两阶段技术路线、数据组织、SpaceNet2 第一阶段、xBD 空文本微调、评价体系、当前问题、后续工作 |
| 插入图表 | WHU/INRIA/Zanzibar 数据预览、SpaceNet2 收敛曲线和可视化、xBD 收敛曲线和可视化 |
| 2026-05-18 11:10 修订 | 增加“先验、工作量和条件控制”思路页；强调一阶段多源建筑数据分组抽样；xBD 阶段不走 VLM 式长文本描述，优先类别控制；新增 SpaceNet2 建筑局部大图对比 |
| 新增局部对比图 | `docs/assets/ppt_0518/spacenet2_large_comparison_01.png`、`docs/assets/ppt_0518/spacenet2_large_comparison_02.png`、`docs/assets/ppt_0518/spacenet2_large_comparison_03.png` |
| 新增可视化脚本 | `scripts/make_spacenet2_large_comparison_assets.py` |
| 当前下载快照 | 2026-05-19 10:28 下载根目录为 `/media/csudxy504/zl/stage1_building_raw`，总占用约 47G；WHU 5.0G/49135 files 且 train/val/test image/mask 已配齐，INRIA 26G/1630 files 且 snapshot 已完成，Zanzibar 16G/53 files；项目盘 `/media/csudxy504/zl` 约 272G 可用 |

### 2026-05-18：第一阶段多源 metadata preview 与可视化检查

| 项目 | 内容 |
| --- | --- |
| 新增转换脚本 | `scripts/build_stage1_multisource_metadata.py` |
| 新增 metadata 可视化脚本 | `scripts/visualize_stage1_metadata_samples.py` |
| 新增 raw 下载可视化脚本 | `scripts/visualize_stage1_raw_downloads.py` |
| Preview config | `configs/stage2/pretrain/stage1_multisource_metadata_preview.yaml` |
| Preview 数据输出 | `data_store/full/stage1_multisource_preview` |
| Preview 样本数 | 64 条，当前全部来自 WHU 已下载的 image/mask 配对 |
| WHU 检查 | `results/dataset_visualization/stage1_multisource_preview/contact_sheet.png`；image/mask/overlay 对齐正常 |
| INRIA raw 检查 | `results/dataset_visualization/stage1_raw_partial/inria_test_images_contact_sheet.png`；原始 test images 可读 |
| INRIA 512 裁剪 | `configs/stage2/pretrain/stage1_inria_building_inpaint_512.yaml`；输出 `data_store/full/stage1_inria_building_inpaint_512`；10678 个有效 patch，train/val=10143/535，过滤 `skipped_small_mask=3902` |
| INRIA 512 可视化 | `results/dataset_visualization/stage1_inria_building_inpaint_512/contact_sheet.png`；image/mask/overlay 对齐正常 |
| Zanzibar 检查 | `results/dataset_visualization/stage1_raw_partial/zanzibar_overview_contact_sheet.png`；低分辨率 overview 与 geojson 近似 overlay 可用，但正式训练 patch 仍需 rasterio/GDAL |
| 下载方式调整 | 当前无 stage1 下载后台服务；WHU/INRIA 可用数据已完成；Zanzibar 只使用已完成的 `train_tier_1` |

### 2026-05-19：data_store 阶段化整理

| 项目 | 内容 |
| --- | --- |
| 新增总说明 | `data_store/README.md` |
| 新增第一阶段说明 | `data_store/stage1/README.md` |
| 新增第二阶段说明 | `data_store/stage2/README.md` |
| 第一阶段入口 | `data_store/stage1/raw`、`data_store/stage1/processed`、`data_store/stage1/previews` |
| 第二阶段入口 | `data_store/stage2/raw`、`data_store/stage2/processed` |
| 整理方式 | 使用软链接组织入口，不移动大数据，保留旧路径兼容现有 config |
| 第一阶段 processed 校验 | `spacenet2_inpaint=8518`，`inria_512_inpaint=10678` |
| 第二阶段 processed 校验 | `xbd_by_damage_all_levels=6533` |
