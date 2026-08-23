# FLUX.2 channel-concat 损毁条件注入 —— 实现改动清单

日期:2026-07-08　·　目标:在 DiffSynth FLUX.2 训练里,把 NeDS 的"pre-event latent + 5通道 one-hot mask + 灾种"条件正规地搬到 klein-4B DiT 上,替换掉之前的"叠色 hack"。

DiffSynth 路径:`/media/csudxy504/zl/DiffSynth-Studio`(下称 DS)。行号基于当前版本。

---

## 0. 已实测确认的架构事实(别再假设)

| 项 | 结论 | 依据 |
| --- | --- | --- |
| **VAE 下采样** | **16×**(512→32×32),**latent 128 通道**,`patch_size=1`(VAE 独自 16×,非 FLUX.1 的 8×+2patch) | 实测 `vae.encode(512)→(1,128,32,32)`;config `patch_size=1,in_channels=128` |
| **x_embedder** | `nn.Linear(128, 3072, bias=False)` | `flux2_dit.py:867` |
| **参考流拼接** | `latents=cat([latents, edit_latents],dim=1)`,输出只取 `[:, :image_seq_len]` | `flux2_image.py:624,643` |
| **参考流 RoPE** | 噪声 token `t=0`;编辑 token `t=10,20…`(`process_image_ids scale=10`);**h,w 空间坐标共享** → 逐位置对齐天然 | `flux2_image.py:521-522,566-573` |
| **timestep** | **单值调制整条序列**,编辑 latent 干净但共享噪声 temb,无 per-token t | `flux2_dit.py:931,936`;`flux2_image.py:634` |

**设计决定(据此)**:
- **pre-event 图 → 走原生编辑路**(`edit_image`,t 偏移 + 空间共享 RoPE)——白捡对齐,不用改架构;
- **5 通道 one-hot mask → 并行投影加法注入噪声 token**(过自训 mask encoder 降到 32×32×C_mask → `mask_proj` 投到 inner_dim → 加到 x_embedder 输出的噪声段;数学等价于通道拼接,但不动 x_embedder)——NeDS 式,one-hot 正交性保留;
- **灾种 → 先进 prompt**(Qwen3/Mistral 文本编码器免费通路),要强控再加 embedding 进 modulation。

---

## 1. Mask encoder(新增模块)

| 文件 | 原代码 | 改后代码 | 为什么 |
| --- | --- | --- | --- |
| `DS/diffsynth/models/flux2_dit.py`(新增类) | 无 | `class Flux2MaskEncoder(nn.Module)`:输入 `(B,5,512,512)` one-hot → 4 层 conv stride-2(16× 下采样到 32×32)→ 输出 `(B, C_mask, 32, 32)`,**输出层正常初始化(⚠️ 不要 zero_module!)**,`C_mask` 取 32(经验起步) | 对齐 VAE 16× → token 网格逐位置对齐;one-hot 不过 VAE,正交性完整 |

⚠️ **双零死锁(critical)**:mask encoder 输出层**必须正常初始化**。零初始化只放在注入点 `mask_proj`(第 2 项)。若 encoder 输出零 + mask_proj 零 → 反向传播互锁:`∂L/∂mask_proj ∝ mask_feat=0`、`∂L/∂encoder ∝ mask_proj.w=0`,两边恒零、mask 通路永远输出零。ControlNet 只零化一处(注入点)。

关键确认点(已定):**总下采样 = 16×**(不是 FLUX.1 的假设),`stride-2 × 4 = 16×`;输出 rearrange `B C H W -> B (H W) C` 对齐 token 序 `1024×C_mask`。

---

## 2. 并行投影注入(替代"扩列+手术"——重构后)

**数学等价**:`Linear(128+C_mask→3072)(cat([latent,mask_feat]))` ≡ `x_embedder(latent) + mask_proj(mask_feat)`(分块矩阵乘)。→ **不动 x_embedder**,加一个独立并行投影层。一次消掉:形状手术、按列 requires_grad、双零死锁。

| 文件 | 原代码 | 改后代码 | 为什么 |
| --- | --- | --- | --- |
| `flux2_dit.py:867`(新增) | 无 | `self.mask_proj = nn.Linear(C_mask, self.inner_dim, bias=False)`;**权重 `nn.init.zeros_`(注入点唯一的零)** | 零在注入点=训练起点等价"无 mask",不破坏预训练;encoder 正常初始化 → 无死锁 |
| `flux2_dit.py:943` | `hidden_states = self.x_embedder(hidden_states)` | `hidden_states = self.x_embedder(hidden_states)` 后:`hidden_states[:, :image_seq_len] += self.mask_proj(mask_feat).to(hidden_states.dtype)`(**切片只加噪声段,免 pad**,见补-C)| 并行相加注入,x_embedder 原样不动 |
| ~~加载手术~~ | ~~权重手术函数~~ | **删除**——x_embedder 原样加载,`strict=True` 都不用碰 | 重构后无形状变化,原"最需小心的一处"消失 |
| 可训 | — | `for p in dit.mask_proj.parameters(): p.requires_grad=True`(mask_encoder 同理),一行完事 | mask_proj 是独立模块,不用按列设 requires_grad;`export_trainable_state_dict` 自动收录 |

---

## 3. 参考流(pre-event)—— 已查清,无需改架构

| 文件 | 现状 | 用法 | 为什么 |
| --- | --- | --- | --- |
| `flux2_image.py:544-556` | `Flux2Unit_EditImageEmbedder`:`edit_image`→VAE encode→`edit_latents`+`edit_image_ids`(t 偏移) | **直接把 pre-event 图当 `edit_image` 喂**(训练已支持 `--extra_inputs "edit_image"`) | klein 多参考编辑预训练已具备"看参考图改图";t 偏移 + h,w 共享 = 逐位置对齐天然,起点比 SD2.1 从零训 condition encoder 高 |

**确认结论**:第 3 项**无架构意外**——参考 token 用帧轴(t)偏移、空间坐标(h,w)共享,不是纯序列偏移。逐位置对齐是天然的。

---

## 4. 数据管线(5 通道 mask 绕过 VAE)

| 文件 | 原代码 | 改后代码 | 为什么 |
| --- | --- | --- | --- |
| `train.py:106-119` `UnifiedDataset` | `data_file_keys="image,edit_image"`,`default_image_operator`(RGB) | 加 `mask` key,**自定义 operator**:读单通道等级 png(0-4)→ one-hot 5 通道 tensor;**插值必须 `nearest`**(bilinear 会把等级插成小数、毁 one-hot) | one-hot 语义,最近邻保正交 |
| `train.py:60-78` `get_pipeline_inputs` / `parse_extra_inputs` | 只处理 image/edit_image | 把 mask tensor 加进 `inputs_shared`,新增 pipeline unit 调 `Flux2MaskEncoder` → `mask_feat`,传到 `model_fn_flux2` | 让 mask 特征进 loss 前的模型调用 |
| 增强(D4) | operator 内对 image 做 | **mask 与 image/edit_image 用同一个随机 D4 变换** | 空间对齐必须一致,否则 mask 与图错位 |
| `flux2_image.py:605 model_fn_flux2` | `latents=cat([latents,edit_latents])` | 加 `mask=None` 形参,把 `mask`+`image_seq_len` 传给 `dit(...)`;注入在 dit 内 **x_embedder 后加法**到噪声段(见补-C) | 见第 2 项(并行投影,非通道拼接)|

---

## 5. 训练参数 / 显存(默认建议)

- **mask_encoder + mask_proj 全训(bf16)+ 主干 LoRA(r=64 起步)**,匹配 klein-4B 体量;
- fp8 主干 + 512px + 梯度检查点(沿用现有单卡配置);**新模块排除出 fp8**(见补-B);
- 解冻靠手动 `requires_grad=True`(补-B),不用改 `--trainable_models`;LoRA 挂 dit 主干。
- ~~待定项(新列 vs 整层 LoRA)已被并行投影重构消解~~。

---

## 6. Prompt dropout(留位,别忘)

| 文件 | 改动 | 为什么 |
| --- | --- | --- |
| `get_pipeline_inputs` 或 dataloader | **10-20% 概率把 prompt 置空** | **主目的:防止灾种文本压过 mask 的空间控制**(保等级控制精度);CFG 是顺带收益(klein Base 未蒸馏,推理可上 CFG)。理由写对——否则以后调 dropout 比例会往错方向调 |

---

## 7. RF loss timestep 采样(抄但要知道抄的是什么)

- ✅ **已读(见补-A)**:`FlowMatchSFTLoss`(`loss.py:14-15`)= **均匀采样索引 × FLUX.2 shift 网格**(非 logit-normal;FLUX 官方训练用 logit-normal → DiffSynth 已知偏差)。
- 训练**照抄现成**,但记为**消融变量**。

---

## Scope 闭合补充(原 3 处待办已读完)

### 补-A. RF loss timestep 采样(第 7 项)—— 已定
- `loss.py:14-15`:`timestep_id = torch.randint(min,max,(1,))` → **均匀采样索引**,网格来自 `set_timesteps(1000, training=True)`(`training_module.py:275`)的 **FLUX.2 shift 调度**(`flow_match.py set_timesteps_flux2`,分辨率相关 shift)。
- **是"均匀索引 × shift 网格",不是 logit-normal**(FLUX 官方训练用 logit-normal → 这是 DiffSynth 的已知偏差,记为消融变量)。照抄现成即可。
- `loss.py:24-25`:`pipe.model_fn(**models, **inputs, timestep=timestep)` → **inputs 里只要有 `mask`,就能透传到 model_fn**。
- **timestep 单值调制干净编辑 token 的影响(记一笔)**:这是 klein 预训练的原生行为,微调照样不动、正确。但**若日后发现 pre-event 参考在高噪声步被"忽略",第一嫌疑处是这里(编辑 token 与噪声共享 temb),不是 mask 通路**——排查方向别搞错。

### 补-B. 可训解冻 + 精度(第 2 项,重构后仅剩这两件)
- **形状手术已删**(见第 2 项重构:并行投影,x_embedder 原样加载 strict=True 即可)。
- **可训解冻**:`freeze_except`([:278])+ 纯 LoRA 会**冻结 base dit(含 mask_encoder、mask_proj)**。→ `switch_pipe_to_training_mode` 之后**手动 `for p in dit.mask_encoder.parameters(): p.requires_grad=True`;mask_proj 同理**。二者是独立模块,一行解冻,`export_trainable_state_dict`([:119-121])只存 requires_grad → 自动进档。
- **精度(⚠️)**:主干 fp8,但 **mask_encoder / mask_proj 是要训的新模块,须保持 bf16/fp32**,别被 `--fp8_models "dit"` 的统一 dtype cast 卷进 fp8(fp8 训不动小模块)。→ 确认 DiffSynth 按模块指定 dtype 的地方(fp8 量化只作用于 dit 主干权重,新增子模块要排除)。

### 补-C. Mask encoder 挂载 + seq 对齐(第 3 项)—— 已定
**设计:mask_encoder 作为 Flux2DiT 的子模块**(随 dit 存/训,不用进 `in_iteration_models`)。注入链:
1. **数据**:`data["mask"]`(5ch one-hot,512)→ parse_extra_inputs/新 unit 放进 `inputs["mask"]`;
2. **`model_fn_flux2`**(`flux2_image.py:605`):加 `mask=None` 形参,把 `mask` 和 `image_seq_len`(=noise token 数,line 621 已有)传给 `dit(...)`;
3. **`Flux2DiT.forward`**(`flux2_dit.py:908`):加 `mask=None, image_seq_len=None`;**加法注入 + 切片(免 pad)**:
   ```
   mask_feat = self.mask_encoder(mask)                       # (B, HW, C_mask)
   assert mask_feat.shape[1] == image_seq_len                # token 顺序防错位(见下)
   hidden_states = self.x_embedder(hidden_states)            # line 943 原行不动,全序列
   hidden_states[:, :image_seq_len] += self.mask_proj(mask_feat).to(hidden_states.dtype)  # 只加噪声段
   ```
   → 与第 2 项并行投影一致;**切片只加前 image_seq_len 个 token**,编辑段(pre-event 参考)天然不受影响,**不需要 pad**(线性无 bias,补零过 mask_proj 也是零,数学等价,何必构造)。

**⚠️ 两个 assert(一行成本防大坑):**
- **token 顺序**:mask_encoder 输出 rearrange 的 `(H W)` 展平顺序必须与 latent token 化一致(都行优先)。错位则 mask 整体转置错排,**而 loss 照降(模型学到错排对应),肉眼极难发现**。→ `assert mask_feat.shape[1]==image_seq_len` + 第⑤步用**非对称 mask**(只左上角一栋 destroyed)生成看位置对不对;
- **dtype**:`mask_proj` 输出与 `x_embedder` 输出相加处 dtype 要一致(主干 fp8 权重以 bf16 算,mask_proj 保 bf16 正好)→ 显式 `.to(hidden_states.dtype)` 保险。

**Units 插入位置**:`flux2_image.py:35` 的 `self.units` 列表,在 `Flux2Unit_EditImageEmbedder()` 后加 `Flux2Unit_MaskLoader()`(仅把 mask tensor 塞进 inputs,不做编码——编码在 dit 内)。

---

## Scope 状态:**全闭合**。7 项 + 3 处补充读完,可进入编码。
动手顺序(重构后):①`Flux2MaskEncoder`(正常初始化)+ `mask_proj`(零初始化)→ ②`model_fn`/`forward` 加 mask 通路(切片加法、只加噪声段)→ ③数据 operator(nearest+one-hot+D4 同变换)→ ④解冻 mask_encoder/mask_proj(bf16,排除 fp8)+ prompt dropout → ⑤单 batch overfit。

**⑤ 验收信号(明确)**:overfit 时**故意跑两次——mask 全零 vs 真 mask,loss 曲线应分开**。分不开=通路没接通(或死锁);分开=mask 真被用上。这个对照直接区分"通路 bug"和"设计问题",别再靠肉眼猜 mask 有没有用。

## 并行 gating TODO(VAE 归因遗留)
- **TODO-1**:生成跑通后抽 minor 合成样本人眼查(过半像 regular 则 categorical 给 minor 加权);
- **TODO-2**:下游消融单盯 minor 类 F1(跌则先疑 decode 端弱化,非条件机制);
- VAE limitations 如实写:建筑区一致 94.6%,净吃 ~3 点(vs JPEG 97.6%),无 minor→regular 系统洗除。
