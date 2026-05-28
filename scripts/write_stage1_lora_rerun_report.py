import argparse
import csv
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
METRIC_KEYS = ["mask_psnr", "mask_ssim", "mask_l1", "crop_psnr", "crop_ssim", "global_psnr", "global_ssim"]


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return ROOT / path


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except Exception:
        return str(path).replace("\\", "/")


def _load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _last_scalar(csv_path: Path):
    if not csv_path.exists():
        return None
    last = None
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            last = row
    if not last:
        return None
    return {"step": int(float(last["step"])), "value": float(last["value"])}


def _metric_mean(metrics, key: str):
    if not metrics:
        return None
    value = (metrics.get("summary") or {}).get(key)
    if isinstance(value, dict):
        value = value.get("mean")
    return value if isinstance(value, (int, float)) else None


def _final_metrics_table(metrics):
    rows = ["| 指标 | mean | std | n |", "| --- | ---: | ---: | ---: |"]
    summary = (metrics or {}).get("summary") or {}
    for key in METRIC_KEYS:
        value = summary.get(key)
        if not isinstance(value, dict):
            continue
        rows.append(
            f"| `{key}` | {value.get('mean', float('nan')):.4f} | "
            f"{value.get('std', float('nan')):.4f} | {value.get('n', '')} |"
        )
    return rows if len(rows) > 2 else ["metrics.json not found yet."]


def _convergence_table(csv_path: Path):
    if not csv_path.exists():
        return ["metric convergence CSV not found yet."]
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    out = [
        "| checkpoint | mask PSNR | mask SSIM | mask L1 | crop PSNR | crop SSIM | global PSNR | global SSIM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        def fmt(key):
            text = row.get(key, "")
            return f"{float(text):.4f}" if text else ""

        out.append(
            f"| {row.get('label', '')} | {fmt('mask_psnr')} | {fmt('mask_ssim')} | {fmt('mask_l1')} | "
            f"{fmt('crop_psnr')} | {fmt('crop_ssim')} | {fmt('global_psnr')} | {fmt('global_ssim')} |"
        )
    return out


def _dataset_table(summary):
    selected = summary.get("selected_by_split", {}) if summary else {}
    out = ["| 数据源 | train | val | total |", "| --- | ---: | ---: | ---: |"]
    for name in ["spacenet2", "inria", "whu"]:
        item = selected.get(name, {})
        train = int(item.get("train", 0))
        val = int(item.get("val", 0))
        out.append(f"| {name} | {train} | {val} | {train + val} |")
    out.append(f"| total | {summary.get('by_split', {}).get('train', '')} | {summary.get('by_split', {}).get('val', '')} | {summary.get('total_samples', '')} |")
    return out


def main():
    p = argparse.ArgumentParser(description="Write the Stage1 LoRA rank32 rerun experiment report.")
    p.add_argument("--run_name", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--curve_dir", required=True)
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--convergence_dir", required=True)
    p.add_argument("--visual_dir", required=True)
    p.add_argument("--dataset_summary", default="data_store/stage1/processed/stage1_building_mix/summary_balanced2500.json")
    p.add_argument("--report_path", required=True)
    args = p.parse_args()

    cfg = _load_yaml(_resolve(args.config))
    dataset_summary = _load_json(_resolve(args.dataset_summary)) or {}
    metrics = _load_json(_resolve(args.eval_dir) / "metrics.json")
    last_loss = _last_scalar(_resolve(args.curve_dir) / "loss.csv")
    last_lr = _last_scalar(_resolve(args.curve_dir) / "lr.csv")

    train_batch = int(cfg.get("train_batch_size", 1))
    grad_accum = int(cfg.get("gradient_accumulation_steps", 1))
    eff_batch = train_batch * grad_accum
    max_steps = int(cfg.get("max_train_steps", 0))
    visits = eff_batch * max_steps
    dataset_size = int(dataset_summary.get("total_samples", 7500))
    epoch_equiv = visits / dataset_size if dataset_size else 0.0

    convergence_dir = _resolve(args.convergence_dir)
    visual_dir = _resolve(args.visual_dir)
    report_path = _resolve(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    rank = cfg.get("rank", "unknown")
    lines = [
        f"# Stage1 LoRA rank{rank} 实验记录",
        "",
        "更新日期：2026-05-22",
        "",
        f"本轮是 rank{rank} 实验，目的之一是补齐中间 checkpoint 的固定验证集指标收敛曲线。",
        "",
        "## 1. 实验目的",
        "",
        "- 验证 Stage1 多源建筑域 inpainting LoRA rank32 是否稳定收敛。",
        "- 每 2000 optimizer step 保存一个轻量 LoRA checkpoint。",
        "- 对每个 checkpoint 使用同一组 val300 样本评估，得到 mask/crop/global 指标收敛曲线。",
        "- 输出每个数据集 8 张清晰可视化样本，辅助判断建筑补全质量。",
        "",
        "## 2. 数据集",
        "",
        f"- 数据目录：`{cfg.get('data_root')}`",
        f"- metadata：`{cfg.get('metadata_path')}`",
        "- 训练使用 balanced2500：SpaceNet2、INRIA、WHU Building 各 2500 张。",
        "",
    ]
    lines.extend(_dataset_table(dataset_summary))

    lines.extend(
        [
            "",
            "## 3. 训练参数",
            "",
            "| 参数 | 设置 |",
            "| --- | --- |",
            f"| base model | `{cfg.get('pretrained_model_name_or_path')}` |",
            f"| train mode | `{cfg.get('train_mode')}` |",
            f"| LoRA rank | `{cfg.get('rank')}` |",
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
            f"| save LoRA checkpoints | `{cfg.get('save_lora_checkpoints')}` |",
            f"| save full accelerator checkpoints | `{cfg.get('save_accelerator_checkpoints')}` |",
            "",
            "## 4. 训练曲线",
            "",
            f"- loss csv：`{_rel(_resolve(args.curve_dir) / 'loss.csv')}`",
            f"- lr csv：`{_rel(_resolve(args.curve_dir) / 'lr.csv')}`",
        ]
    )
    if last_loss:
        lines.append(f"- last loss：`{last_loss['value']:.6f}` at step `{last_loss['step']}`")
    if last_lr:
        lines.append(f"- last lr：`{last_lr['value']:.8f}` at step `{last_lr['step']}`")
    lines.extend(
        [
            "",
            f"![loss]({_rel(_resolve(args.curve_dir) / 'loss.png')})",
            "",
            f"![lr]({_rel(_resolve(args.curve_dir) / 'lr.png')})",
            "",
            "## 5. 指标收敛曲线",
            "",
            "评估口径：每个 checkpoint 在相同 val300 上生成图像，再计算 mask/crop/global 指标。",
            "",
            f"![metric convergence]({_rel(convergence_dir / 'metric_convergence_curves.png')})",
            "",
        ]
    )
    lines.extend(_convergence_table(convergence_dir / "metric_convergence_points.csv"))

    lines.extend(
        [
            "",
            "## 6. final 指标结果",
            "",
            f"- final eval dir：`{_rel(_resolve(args.eval_dir))}`",
            f"- metrics：`{_rel(_resolve(args.eval_dir) / 'metrics.json')}`",
            "",
        ]
    )
    lines.extend(_final_metrics_table(metrics))

    lines.extend(
        [
            "",
            "## 7. 可视化结果",
            "",
            "每个数据集选 8 张 val 样本，列顺序为：condition / mask / masked input / generated / target。",
            "",
            f"![spacenet2]({_rel(visual_dir / 'spacenet2_8samples_contact_sheet.png')})",
            "",
            f"![inria]({_rel(visual_dir / 'inria_8samples_contact_sheet.png')})",
            "",
            f"![whu]({_rel(visual_dir / 'whu_8samples_contact_sheet.png')})",
            "",
            "## 8. 阶段性结论",
            "",
            "- 本轮 rank32 重跑的核心判断应以 checkpoint 指标曲线为准，而不是只看 final 单点。",
            "- mask 指标比 global 指标更重要，因为 global 会被大面积未修改背景抬高。",
            "- crop 指标用于观察建筑与周围上下文是否衔接自然。",
            "- 如果 mask/crop 指标在后半段仍持续改善，说明 24000 step 可能还没完全饱和；如果多点平台期明显，则可以把 rank32 作为 Stage1 baseline。",
            "- 后续需要与 rank64、rank16 或 Stage2 xBD damage prompt 下游结果放在同一验证协议下比较。",
            "",
            "## 9. 产物路径",
            "",
            f"- config：`{_rel(_resolve(args.config))}`",
            f"- output：`{_rel(_resolve(args.output_dir))}`",
            f"- lightweight checkpoints：`{_rel(_resolve(args.output_dir) / 'lora_checkpoints')}`",
            f"- convergence assets：`{_rel(convergence_dir)}`",
            f"- visual assets：`{_rel(visual_dir)}`",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {_rel(report_path)}")


if __name__ == "__main__":
    main()
