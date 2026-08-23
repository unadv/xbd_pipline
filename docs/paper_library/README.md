---
title: 论文梳理库 - 入口
tags:
  - paper-library
  - index
created: 2026-06-01
updated: 2026-06-01
---

# 论文梳理库

## 我的小论文核心定位

> **任务**：xBD 建筑损毁场景下的条件扩散 inpainting，通过把 no_damage 建筑"造"成损毁建筑（destroyed 为主）来缓解类别不平衡，验证合成数据对下游变化/损毁检测的增益。

**三阶段路线**：

1. **Stage1**：多源遥感建筑域 inpainting 预训练（SpaceNet2 + INRIA + WHU + xBD-pre，4 源 29408）
2. **Stage2**：xBD damage-conditioned inpainting 微调（damage prompt + composite target + mask-aware crop）
3. **Stage3**：合成数据增强下游 ChangeOS（real-only / synth-only / real+synth 对照 + scaling curve）

## 文献库分级

| 分级 | 文件 | 数量 | 用途 |
| --- | --- | ---: | --- |
| ⭐⭐⭐ 必引核心 | [[01_必引核心]] | ~12 | 论文 Related Work 主线 |
| ⭐⭐ 强相关 | [[02_强相关]] | ~17 | 充实 Related Work、Method、Discussion |
| ⭐ 弱相关 | [[03_弱相关]] | ~13 | CD 方法演进的"一句话过"列表 |
| ✗ 不相关 | [[04_不相关_已剔除]] | ~12 | 与课题方向不符，从引用库剔除 |
| ⚠ 待补充 | [[05_待补充]] | ~8 | 库里缺失但必须引用的关键文献 |

## 横向视图

- [[06_按论文章节组织]] — 按 Introduction / Related Work / Method / Experiments / Discussion 章节给出引用建议
- [[07_按贡献点组织]] — 按"4 源 Stage1 / damage-conditioned Stage2 / 合成补齐类别不平衡"三个 contribution 找对照

## 论文核心 contribution

| ID | Contribution | 核心对照工作 |
| --- | --- | --- |
| C1 | 四源（含 xBD-pre）建筑域统一 inpainting 预训练 | [[B3-CDG]]（三源），[[ChangeAnywhere]] |
| C2 | composite target + mask-aware crop + damage prompt 协议（解决 SD inpainting 在 xBD 上"mask 外协议矛盾"的 bug） | [[B3-CDG]]，[[ChangeBridge]] |
| C3 | 反事实合成：no_damage → destroyed，针对性补齐类别不平衡 | [[DisasterGAN]]，[[Sun-2025-MCFWGAN]]，[[HySCDG]] |
| C4 | 按 damage_level 分组评估 + crop-based metric framework | [[Benson-2020-OOD]] |
| C5 | 合成数据 scaling curve 揭示边际收益规律 | （新颖，无直接对照）|

## Obsidian 使用建议

- 文件用 `[[ 双链 ]]` 互相引用
- 标签：`#paper-library/必引` / `#paper-library/强相关` / `#paper-library/待补`
- 在 graph view 里可以看到这些文献按 contribution 的聚类
- 推荐插件：Dataview（按 tag/frontmatter 自动列表）、Citation（管 BibTeX）

## 同步约定

整个 `docs/` 目录作为 Obsidian vault 通过 Syncthing 同步。
- `docs/paper_library/` — 文献梳理（本目录）
- `docs/experiments/` — 实验记录
- `docs/assets/` — 图片资源
- `docs/archive/` — 历史归档

修改任何 md 文件后 Syncthing 自动同步到云端 / 其他设备。
