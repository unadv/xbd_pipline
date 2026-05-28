# Stage3 ChangeOS 小样本下游验证协议

## 1. 结论先行

Stage3 正式实验应基于 ChangeOS，而不是当前的 `TinyChangeUNet` smoke baseline。

小样本下游任务建议同时保留两条初始化路线：

| 初始化路线 | 含义 | 用途 |
| --- | --- | --- |
| `imagenet` | 只使用 ChangeOS ResNet backbone 的 ImageNet 预训练，不加载 xBD 任务权重 | 弱 baseline，检验少量 xBD 标注从通用预训练开始能学到多少 |
| `xbd_pretrained` | 从已经在 xBD/xView2 上训练过的 ChangeOS checkpoint 继续微调 | 主实验路线，检验 Stage2 生成数据能否在强任务先验上进一步提升 few-shot 性能 |

论文中更有说服力的是：固定 `xbd_pretrained` 初始化，对比 `real-only` 和 `real+synth`。`imagenet` 初始化可以作为补充 baseline。

## 2. 推荐主实验

使用 5 类 xView2/xBD 协议：

- localization：建筑定位。
- damage assessment：`0 background / 1 no-damage / 2 minor / 3 major / 4 destroyed`。
- 指标：xView2 official-style `final_f1`，并保留 localization F1 和 damage F1。

配置文件：

`configs/stage3/changeos_xview2_fewshot_r50.py`

## 3. 运行 real-only baseline

当前已下载并转换好的官方 ChangeOS R50 权重：

`weights/changeos/changeos_r50_official_v0.2_state_dict.pth`

```bash
PYTHON_BIN=/path/to/python \
CONFIG_PATH=configs/stage3/changeos_xview2_fewshot_r50.py \
GENERATE_SYNTH=false \
FEWSHOT_LEVELS=0.01,0.05,0.10 \
TRAIN_SEEDS=42,43,44 \
INIT_SOURCE=xbd_pretrained \
XBD_PRETRAINED_CHECKPOINT=weights/changeos/changeos_r50_official_v0.2_state_dict.pth \
bash scripts/run_stage3_ablation.sh
```

## 4. 运行 real+synth 对比

```bash
PYTHON_BIN=/path/to/python \
CONFIG_PATH=configs/stage3/changeos_xview2_fewshot_r50.py \
GENERATE_SYNTH=true \
SYNTH_MODE=two_step \
FEWSHOT_LEVELS=0.01,0.05,0.10 \
TRAIN_SEEDS=42,43,44 \
ABLATION_RATIOS=0.5,1.0,2.0 \
MAIN_RATIO=1.0 \
INIT_SOURCE=xbd_pretrained \
XBD_PRETRAINED_CHECKPOINT=weights/changeos/changeos_r50_official_v0.2_state_dict.pth \
bash scripts/run_stage3_ablation.sh
```

## 5. 初始化说明

`INIT_SOURCE` 支持：

- `scratch`：完全从头训练，通常不用于主实验。
- `imagenet`：默认，只用 ResNet ImageNet 预训练。
- `checkpoint`：加载任意外部 ChangeOS checkpoint。
- `xbd_pretrained`：加载 xBD/xView2 已训练 ChangeOS checkpoint，推荐主实验使用。

如果 checkpoint 的 damage head 类别数和当前 config 不一致，先过滤 head：

```bash
python scripts/prepare_changeos_init_checkpoint.py \
  --src /path/to/source_checkpoint.pth \
  --dst weights/changeos/filtered_init.pth \
  --drop_default_heads
```

如果使用 5 类 xView2/xBD config，通常不需要过滤；如果使用 binary damage config，则大概率需要过滤 damage classifier head。
