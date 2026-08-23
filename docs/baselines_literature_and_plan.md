# 对比基线:文献调研 + 落地方案

面向本工作(**k=10 少样本 · 跨灾害 · 双时相 BDA · 生成式适配**)的基线梳理。核心原则:
**绝对不与"全监督同域 SOTA(~0.7–0.8)"直接比**——那是不同问题;本设定下所有方法都低(0.2–0.4),比的是**相对高低**与**方法家族的完整覆盖**。

## 一、文献里这类工作都比什么(三条谱系)

### 谱系 A — BDA 跨域迁移(NeDS / STCA 主线)
- **NeDS**(Zheng et al., RSE 2025)对比:通用 UDA 的 **AdaptSeg、FDA**(需 pre+post,有"时间窗"问题)+ **STCA**(只需目标灾前图,是它超过的 SOTA)。
- **STCA**(Zheng, RSE 2024,*Towards transferable BDA via unsupervised single-temporal change adaptation*):用 STAR 单时相监督 + ChangeStar,构造伪双时相,只用目标灾前图适配。
- **跨灾害 DA(Ida-BD)**(arXiv 2603.14694)对比:`source-only` / `+经典增强(CLAHE/边缘/USM)` / `监督DA微调` / `无监督DA-CORAL` / `xView2 冠军(集成)`。

### 谱系 B — 无标注/测试时适配
- **TENT、SHOT、CoTTA**:同 backbone 上 label-free 适配,近年 BDA/DA 论文标配对照。

### 谱系 C — 少样本生成式增强(= 本工作 ④ 的机制出处)
- **DataDream**(ECCV 2024):few-shot LoRA 微调扩散模型再生成 —— **与 ④ 同机制**(但用**通用**文生图,非损毁专用)。
- **DA-Fusion**、**LoFT**(2025,逐图 LoRA);该领域常见基线:Diff-Aug/Diff-Gen/Diff-Mix/Diff-II/RealGuidance。

## 二、本工作当前基线覆盖

| 家族 | 档 | 状态 |
| --- | --- | --- |
| 无适配地板 | source-only(官方 ChangeOS 零迁移) | ✅ 已跑(Turkey 0.222 / Pakistan 0.252 / santa-rosa 0.591∈xBD / Tonga 0.257) |
| 分类器侧(k 标注) | ② 监督微调 | ✅ |
| 非生成合成 | copy-paste 增强 | ✅ Turkey 0.280 / Pakistan 0.298 |
| 非生成合成 | 经典增强(翻转/旋转/色彩) | ✅ Turkey 0.257 / Pakistan 0.220(低于地板,过拟合反伤) |
| 无标注 TTA | **AdaBN**(只更新 BN 统计) | ✅ Turkey 0.262 / Pakistan 0.334(自检通过:none 模式复现 0.222) |
| 无标注 TTA | TENT(熵最小化) | ⚠️ 崩溃(batch=1+前景稀疏,退化~0.003),如实记为"失效" |
| 生成合成(冻结) | ③ 冻结 NeDS | ✅ |
| 生成合成(适配) | ④ 适配 NeDS(本文) | ✅ |

**排序(两个远域已稳):** `①② < source-only < copy-paste < ③冻结 < ④适配`。

## 三、还缺的两个家族 + 落地方案

### 1) label-free 适配(TENT / AdaBN)— 中等成本
- **做法**:官方 ChangeOS 载入 `torchange.models.changeos.ChangeOS`(真 nn.Module,含 BN),在目标测试图上 **只更新 BN 统计(AdaBN)** 或 **最小化预测熵、更新 BN 仿射参数(TENT)**,零标注。
- **风险**:Siamese + object-vote 推理接口需与 `eval_official_changeos.py` 对齐;**用"关闭适配时应复现 source-only 0.222"作为正确性自检**,不通过就不报数。
- **产出**:一个 label-free 适配基线,对齐谱系 B。

### 2) STCA(SOTA)— 高成本(需全量复现)
- **现状**:HF 上**无** STCA-on-xBD 现成权重(EVER-Z 只有 BRIGHT 上的 ChangeStar)。需用 `torchange` + `ever` 框架,以 `changestar_1xd.py`(GeneralizedSTAR / UniBitemporalSupervisedLoss)在 **xBD 源域**做 STAR 单时相监督训练,再用**目标灾前图**适配,最后按同一 xView2 metric 评估。
- **代码**:`Z-Zheng/pytorch-change-models`(已 clone 到 scratchpad),配置参考 `torchange/configs/changeos/cos_r50.py` 与 `configs/changen2/*cstar*`。
- **成本**:单卡 3090 上 ChangeStar 全 xBD 训练 = 多 GPU-小时~天,且需迭代 config/数据格式。**建议作为专门任务、确认后再投 GPU**,不在无人值守会话里盲跑。

## 四、DataDream 式对照(谱系 C,强化定位,较贵)
- 用**通用 SD**(无 NeDS 损毁条件)做 few-shot LoRA 再生成 → 证明"**损毁专用生成器(NeDS)优于通用扩散**"。需搭通用扩散 pre→post pipeline,**贵**,列为可选。

## 五、建议优先级
1. ✅ 经典增强、copy-paste、AdaBN(本轮自动完成,已入主表)
2. ⚠️ TENT 崩溃(如实记一笔,AdaBN 代表 TTA)
3. **STCA**(SOTA,需你拍板投 GPU 的专门任务)—— **当前唯一大缺口**
4. DataDream 式通用扩散对照(可选,强化定位)
5. k=5/20 预算曲线 + 多种子稳健性
