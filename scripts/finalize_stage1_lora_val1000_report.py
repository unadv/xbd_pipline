import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]

HIGHER_BETTER = {
    "mask_psnr",
    "mask_ssim",
    "crop_psnr",
    "crop_ssim",
    "global_psnr",
    "global_ssim",
}
LOWER_BETTER = {
    "mask_l1",
    "mask_lpips",
    "crop_lpips",
    "crop_fid",
    "crop_kid_mean",
    "crop_cmmd",
}
TABLE_KEYS = [
    "mask_psnr",
    "mask_ssim",
    "mask_l1",
    "mask_lpips",
    "crop_psnr",
    "crop_ssim",
    "crop_lpips",
    "crop_fid",
    "crop_kid_mean",
    "crop_cmmd",
]


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def _rel_from_report(path: Path, report_path: Path) -> str:
    try:
        return str(path.resolve().relative_to(report_path.parent.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def _rel_root(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def _load_yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path):
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            clean = dict(row)
            for key, value in list(clean.items()):
                if key in {"label", "metrics_json"}:
                    continue
                if value == "":
                    clean[key] = None
                else:
                    try:
                        clean[key] = float(value)
                    except ValueError:
                        pass
            rows.append(clean)
    return rows


def _fmt(value, digits=4):
    if value is None or value == "":
        return ""
    return f"{float(value):.{digits}f}"


def _score_best(rows):
    scores = {row["label"]: 0 for row in rows}
    for key in sorted(HIGHER_BETTER | LOWER_BETTER):
        candidates = [row for row in rows if isinstance(row.get(key), (int, float))]
        if not candidates:
            continue
        if key in HIGHER_BETTER:
            best_value = max(row[key] for row in candidates)
        else:
            best_value = min(row[key] for row in candidates)
        for row in candidates:
            if row[key] == best_value:
                scores[row["label"]] += 1
    def order(label):
        if label == "final":
            return 10**9
        try:
            return int(float(label))
        except ValueError:
            return 10**8
    return sorted(scores, key=lambda label: (-scores[label], order(label)))[0], scores


def _metric_winners(rows):
    winners = {}
    for key in TABLE_KEYS:
        candidates = [row for row in rows if isinstance(row.get(key), (int, float))]
        if not candidates:
            continue
        if key in HIGHER_BETTER:
            best = max(candidates, key=lambda row: row[key])
        else:
            best = min(candidates, key=lambda row: row[key])
        winners[key] = best["label"]
    return winners


def _copy_if_exists(src: Path, dst: Path):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _make_visuals(eval_prefix: str, best_label: str, asset_dir: Path):
    eval_dir = ROOT / "results" / "evaluation" / f"{eval_prefix}_{best_label}_val1000"
    eval_index = eval_dir / "eval_index.jsonl"
    visual_dir = asset_dir / f"visuals_checkpoint{best_label}"
    if not eval_index.exists():
        return visual_dir, False
    subprocess.check_call(
        [
            sys.executable,
            str(ROOT / "scripts" / "make_stage1_lora_dataset_contact_sheets.py"),
            "--eval_index",
            str(eval_index),
            "--output_dir",
            str(visual_dir),
            "--samples_per_dataset",
            "8",
            "--cell_width",
            "260",
        ],
        cwd=str(ROOT),
    )
    return visual_dir, True


def main():
    parser = argparse.ArgumentParser(description="Finalize Stage1 LoRA val1000 full-metrics report.")
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--curve_dir", required=True)
    parser.add_argument("--asset_dir", required=True)
    parser.add_argument("--eval_prefix", required=True)
    parser.add_argument("--report_path", required=True)
    parser.add_argument("--dataset_summary", default="data_store/stage1/processed/stage1_building_mix/summary_balanced2500.json")
    args = parser.parse_args()

    config_path = _resolve(args.config)
    output_dir = _resolve(args.output_dir)
    curve_dir = _resolve(args.curve_dir)
    asset_dir = _resolve(args.asset_dir)
    report_path = _resolve(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    asset_dir.mkdir(parents=True, exist_ok=True)

    cfg = _load_yaml(config_path)
    dataset_summary = _load_json(_resolve(args.dataset_summary)) or {}
    csv_path = asset_dir / "metric_convergence_points.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"metric convergence CSV not found: {csv_path}")

    rows = _read_csv(csv_path)
    if not rows:
        raise ValueError(f"metric convergence CSV is empty: {csv_path}")
    best_label, scores = _score_best(rows)
    winners = _metric_winners(rows)

    visual_dir, visual_ok = _make_visuals(args.eval_prefix, best_label, asset_dir)
    _copy_if_exists(curve_dir / "loss.png", asset_dir / "loss.png")
    _copy_if_exists(curve_dir / "lr.png", asset_dir / "lr.png")
    _copy_if_exists(curve_dir / "loss.csv", asset_dir / "loss.csv")
    _copy_if_exists(curve_dir / "lr.csv", asset_dir / "lr.csv")

    rank = cfg.get("rank", "unknown")
    train_batch = int(cfg.get("train_batch_size", 1))
    grad_accum = int(cfg.get("gradient_accumulation_steps", 1))
    eff_batch = train_batch * grad_accum
    max_steps = int(cfg.get("max_train_steps", 0))
    visits = eff_batch * max_steps
    dataset_size = int(dataset_summary.get("total_samples", 7500))
    epoch_equiv = visits / dataset_size if dataset_size else 0.0

    lines = [
        f"# Stage1 LoRA Rank{rank} 训练评估报告（val1000 full metrics）",
        "",
        "更新日期：2026-05-25",
        "",
        f"本报告记录 `{args.run_name}` 的训练和 val1000 全指标评估结果。评估覆盖每 2000 step 保存的 LoRA checkpoint，并包含 final 权重。",
        "",
        "## 1. 实验目的",
        "",
        "Stage1 的目标是学习多源遥感建筑区域的 inpainting 先验，为后续 Stage2 xBD 灾损生成微调提供初始化。该阶段只评估建筑补全质量，不直接判断 minor / major / destroyed 等灾损等级生成能力。",
        "",
        "## 2. 数据设置",
        "",
        f"- 训练 metadata：`{cfg.get('metadata_path')}`",
        "- 训练数据：SpaceNet2、INRIA、WHU Building 各 2500 张，总计 7500 张。",
        "- 评估数据：`metadata.jsonl` 的 val split 抽取 1000 张，不使用 balanced2500 内部只有 382 张的 val。",
        "",
        "| 数据集 | train | val | total |",
        "| --- | ---: | ---: | ---: |",
    ]
    selected = dataset_summary.get("selected_by_split", {})
    for name in ["spacenet2", "inria", "whu"]:
        item = selected.get(name, {})
        train = int(item.get("train", 0))
        val = int(item.get("val", 0))
        lines.append(f"| {name} | {train} | {val} | {train + val} |")
    lines.append(f"| total | {dataset_summary.get('by_split', {}).get('train', '')} | {dataset_summary.get('by_split', {}).get('val', '')} | {dataset_summary.get('total_samples', '')} |")

    lines.extend(
        [
            "",
            "## 3. 训练参数",
            "",
            "| 参数 | 设置 |",
            "| --- | --- |",
            f"| base model | `{cfg.get('pretrained_model_name_or_path')}` |",
            f"| train mode | `{cfg.get('train_mode')}` |",
            f"| LoRA rank | `{rank}` |",
            f"| resolution | `{cfg.get('resolution')}` |",
            f"| batch size | `{train_batch}` |",
            f"| gradient accumulation | `{grad_accum}` |",
            f"| effective batch | `{eff_batch}` samples / optimizer step |",
            f"| max train steps | `{max_steps}` |",
            f"| sample visits | `{visits}` |",
            f"| epoch equivalent | `{epoch_equiv:.2f}` |",
            f"| learning rate | `{cfg.get('learning_rate')}` |",
            f"| scheduler | `{cfg.get('lr_scheduler')}` |",
            f"| mixed precision | `{cfg.get('mixed_precision')}` |",
            f"| checkpoint interval | `{cfg.get('checkpointing_steps')}` steps |",
            "",
            "## 4. 训练曲线",
            "",
            f"![loss]({_rel_from_report(asset_dir / 'loss.png', report_path)})",
            "",
            f"![lr]({_rel_from_report(asset_dir / 'lr.png', report_path)})",
            "",
            "## 5. 指标收敛曲线",
            "",
            f"![metric convergence]({_rel_from_report(asset_dir / 'metric_convergence_curves.png', report_path)})",
            "",
            "完整曲线数据：",
            "",
            f"- `{_rel_root(asset_dir / 'metric_convergence_points.csv')}`",
            f"- `{_rel_root(asset_dir / 'metric_convergence_points.json')}`",
            "",
            "## 6. val1000 指标结果",
            "",
            "| checkpoint | mask PSNR | mask SSIM | mask L1 | mask LPIPS | crop PSNR | crop SSIM | crop LPIPS | crop FID | crop KID | crop CMMD |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row.get('label')} | "
            f"{_fmt(row.get('mask_psnr'))} | {_fmt(row.get('mask_ssim'))} | {_fmt(row.get('mask_l1'))} | {_fmt(row.get('mask_lpips'))} | "
            f"{_fmt(row.get('crop_psnr'))} | {_fmt(row.get('crop_ssim'))} | {_fmt(row.get('crop_lpips'))} | "
            f"{_fmt(row.get('crop_fid'))} | {_fmt(row.get('crop_kid_mean'), 6)} | {_fmt(row.get('crop_cmmd'), 6)} |"
        )

    lines.extend(
        [
            "",
            "## 7. 最佳 checkpoint 判断",
            "",
            f"按主要指标胜出次数统计，当前综合推荐 checkpoint 为：`{best_label}`。",
            "",
            "| 指标 | 最优 checkpoint |",
            "| --- | --- |",
        ]
    )
    for key in TABLE_KEYS:
        if key in winners:
            lines.append(f"| `{key}` | `{winners[key]}` |")
    lines.append("")
    lines.append(f"综合胜出次数：`{json.dumps(scores, ensure_ascii=False)}`")

    lines.extend(
        [
            "",
            "## 8. 可视化结果",
            "",
            f"以下可视化使用综合推荐的 `{best_label}`。每个数据集展示 8 张样本，每一行从左到右为：`condition | mask | masked input | generated | target`。",
            "",
        ]
    )
    if visual_ok:
        lines.extend(
            [
                "### SpaceNet2",
                "",
                f"![spacenet2]({_rel_from_report(visual_dir / 'spacenet2_8samples_contact_sheet.png', report_path)})",
                "",
                "### INRIA",
                "",
                f"![inria]({_rel_from_report(visual_dir / 'inria_8samples_contact_sheet.png', report_path)})",
                "",
                "### WHU Building",
                "",
                f"![whu]({_rel_from_report(visual_dir / 'whu_8samples_contact_sheet.png', report_path)})",
                "",
            ]
        )
    else:
        lines.append("可视化未生成：最佳 checkpoint 的 `eval_index.jsonl` 不存在。")

    lines.extend(
        [
            "## 9. 阶段性结论",
            "",
            f"1. Rank{rank} 训练已经完成，轻量 LoRA checkpoints 和 final 权重均已保存。",
            f"2. 本轮主评估使用 val1000，全 checkpoint 指标曲线已生成，可直接与 rank32 的 val1000 结果对比。",
            f"3. 当前建议优先比较 rank32 的推荐 checkpoint 与 rank{rank} 的 `{best_label}`，不要只比较 final 单点。",
            "4. 如果 rank64 没有在 mask/crop LPIPS、CMMD、FID 上明显优于 rank32，则 Stage1 可以保留 rank32 作为更轻量的基线。",
            "",
            "## 10. 输出索引",
            "",
            f"- config：`{_rel_root(config_path)}`",
            f"- checkpoints：`{_rel_root(output_dir / 'lora_checkpoints')}`",
            f"- final LoRA：`{_rel_root(output_dir / 'final')}`",
            f"- 评估结果：`results/evaluation/{args.eval_prefix}_*_val1000/`",
            f"- 图表和可视化：`{_rel_root(asset_dir)}`",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {_rel_root(report_path)}")


if __name__ == "__main__":
    main()
