import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]


def _parse_int_csv(text: str) -> List[int]:
    """解析如 '2000,4000' 的 CSV，返回去重并排序后的正整数列表。"""
    out = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        out.append(int(token))
    if not out:
        raise ValueError("empty integer list")
    return sorted(set(out))


def parse_args():
    """里程碑式 stage3 训练调度的命令行参数。"""
    p = argparse.ArgumentParser(description="Run Stage3 ChangeOS training with fixed milestone checkpoints")
    p.add_argument("--config_path", type=str, default="configs/stage3/changeos_cos_r50.py")
    p.add_argument("--train_dataset_dir", type=str, required=True)
    p.add_argument("--val_dataset_dir", type=str, default="")
    p.add_argument("--model_dir", type=str, required=True)
    p.add_argument("--python_bin", type=str, default=sys.executable)
    p.add_argument("--trainer", type=str, default="th_ddp")
    p.add_argument("--mixed_precision", type=str, default="fp16", choices=["fp32", "fp16", "bf16"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--milestones", type=str, default="2000,4000,6000,8000")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--eval_epoch_interval", type=int, default=10)
    p.add_argument("--eval_inference_mode", type=str, default="object", choices=["object", "pixel"])
    p.add_argument("--master_port", type=int, default=29500)
    p.add_argument(
        "--init_source",
        type=str,
        default="imagenet",
        choices=["scratch", "imagenet", "checkpoint", "xbd_pretrained"],
        help=(
            "Initialization protocol. 'imagenet' uses the config backbone pretraining only; "
            "'checkpoint' and 'xbd_pretrained' load --init_checkpoint through ChangeOS GLOBAL.weight.path."
        ),
    )
    p.add_argument("--init_checkpoint", type=str, default="")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--project_root", type=str, default=str(ROOT))
    return p.parse_args()


def _checkpoint_path(model_dir: Path, step: int) -> Path:
    """到达里程碑后应存在的 checkpoint 文件路径。"""
    return model_dir / f"checkpoint-{step}.pth"


def _build_command(args, milestone: int) -> List[str]:
    """
    构建一次训练命令，目标为“绝对”里程碑步数。

    关键点：每次运行使用 train.num_iters=<milestone> 且
    train.resume_from_last=True，会从 model_dir 的最新 checkpoint
    继续训练直到达到该绝对步数。
    """
    cmd = [
        args.python_bin,
        "-m",
        "stages.stage3_changeos.ever_train_entry",
        "--config_path",
        args.config_path,
        "--model_dir",
        args.model_dir,
        "--trainer",
        args.trainer,
        "--mixed_precision",
        args.mixed_precision,
        "--seed",
        str(args.seed),
    ]

    if args.val_dataset_dir:
        cmd += [
            "--val_dataset_dir",
            args.val_dataset_dir,
            "--eval_epoch_interval",
            str(args.eval_epoch_interval),
            "--eval_inference_mode",
            args.eval_inference_mode,
        ]

    if args.init_source == "scratch":
        cmd += [
            "model.params.encoder.params.pretrained",
            "False",
        ]

    if args.init_source in {"checkpoint", "xbd_pretrained"}:
        if not args.init_checkpoint:
            raise ValueError(f"--init_checkpoint is required when --init_source={args.init_source}")
        # Initialize from an external checkpoint for few-shot fine-tuning.
        cmd += [
            "model.params.GLOBAL.weight.path",
            args.init_checkpoint,
        ]

    cmd += [
        "data.train.params.dataset_dir",
        args.train_dataset_dir,
        "train.num_iters",
        str(milestone),
        "train.resume_from_last",
        "True",
        "train.save_ckpt_interval_epoch",
        "100000",
        # 基于 epoch 的周期存盘几乎被禁用；调度器只关心里程碑步数的 checkpoint。
    ]

    if args.trainer in {"base", "local"}:
        cmd += [
            "data.train.params.sampler_type",
            "RandomSampler",
            "train.distributed",
            "False",
            "train.sync_bn",
            "False",
        ]

    if args.batch_size is not None:
        cmd += ["data.train.params.batch_size", str(args.batch_size)]
    if args.num_workers is not None:
        cmd += ["data.train.params.num_workers", str(args.num_workers)]
        if args.num_workers == 0:
            cmd += ["data.train.params.prefetch_factor", "None"]

    return cmd


def _build_env(args) -> dict:
    """准备运行环境，确保 trainer 以单进程 DDP 方式启动。"""
    env = os.environ.copy()
    env.setdefault("LOCAL_RANK", "0")
    env.setdefault("RANK", "0")
    env.setdefault("WORLD_SIZE", "1")
    env.setdefault("MASTER_ADDR", "127.0.0.1")
    env.setdefault("MASTER_PORT", str(args.master_port))

    vendor_path = str((Path(args.project_root).resolve() / "vendor" / "torchange").resolve())
    py_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{vendor_path}{os.pathsep}{py_path}" if py_path else vendor_path
    return env


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    model_dir = Path(args.model_dir).resolve()
    model_dir.mkdir(parents=True, exist_ok=True)

    milestones = _parse_int_csv(args.milestones)
    if any(step <= 0 for step in milestones):
        raise ValueError("milestones must be positive")

    env = _build_env(args)
    # 轻量进度文件，便于断点续跑和排查问题。
    progress = {
        "model_dir": str(model_dir),
        "train_dataset_dir": str(Path(args.train_dataset_dir).resolve()),
        "val_dataset_dir": str(Path(args.val_dataset_dir).resolve()) if args.val_dataset_dir else "",
        "init_source": args.init_source,
        "init_checkpoint": str(Path(args.init_checkpoint).resolve()) if args.init_checkpoint else "",
        "eval_epoch_interval": args.eval_epoch_interval if args.val_dataset_dir else None,
        "eval_inference_mode": args.eval_inference_mode if args.val_dataset_dir else None,
        "milestones": milestones,
        "runs": [],
    }

    for step in milestones:
        ckpt = _checkpoint_path(model_dir, step)
        if args.init_source in {"checkpoint", "xbd_pretrained"} and not Path(args.init_checkpoint).exists():
            raise FileNotFoundError(f"init checkpoint not found: {args.init_checkpoint}")
        if ckpt.exists() and args.skip_existing:
            # 快速路径：里程碑 checkpoint 已存在，直接跳过。
            progress["runs"].append(
                {
                    "milestone": step,
                    "checkpoint": str(ckpt),
                    "status": "skipped_existing",
                }
            )
            continue

        cmd = _build_command(args, step)
        # 先落盘命令，便于复现实验。
        progress["runs"].append(
            {
                "milestone": step,
                "checkpoint": str(ckpt),
                "status": "running",
                "command": " ".join(shlex.quote(x) for x in cmd),
            }
        )
        (model_dir / "train_progress.json").write_text(
            json.dumps(progress, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # 在项目根目录执行，确保相对配置路径可用。
        subprocess.run(cmd, cwd=project_root, env=env, check=True)

        # 强校验：必须产出对应里程碑的 checkpoint。
        if not ckpt.exists():
            raise RuntimeError(f"expected checkpoint not found: {ckpt}")

        progress["runs"][-1]["status"] = "done"
        (model_dir / "train_progress.json").write_text(
            json.dumps(progress, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    print(f"stage3 changeos training done: {model_dir}")


if __name__ == "__main__":
    main()
