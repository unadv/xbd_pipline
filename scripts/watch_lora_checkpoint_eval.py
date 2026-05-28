import argparse
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return ROOT / path


def _run(cmd):
    print(" ".join(str(x) for x in cmd), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=str(ROOT), check=True)


def _discover_ready_checkpoints(run_root: Path):
    ckpt_root = run_root / "lora_checkpoints"
    if not ckpt_root.exists():
        return []
    out = []
    for path in ckpt_root.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        weight = path / "pytorch_lora_weights.safetensors"
        if not weight.exists():
            continue
        try:
            step = int(path.name.split("-")[-1])
        except ValueError:
            continue
        out.append((step, weight))
    return sorted(out)


def _eval_one(args, label: str, step: int, lora_path: Path):
    eval_dir = _resolve(args.output_root) / f"{args.run_name}_{label}_val{args.max_samples}"
    metrics_json = eval_dir / "metrics.json"
    if metrics_json.exists() and not args.overwrite:
        print(f"skip existing metrics: {metrics_json.relative_to(ROOT)}", flush=True)
        return

    _run(
        [
            sys.executable,
            "scripts/generate_stage2_inpaint_eval_outputs.py",
            "--base_model",
            args.base_model,
            "--stage2_lora_path",
            str(lora_path.relative_to(ROOT)),
            "--data_root",
            args.data_root,
            "--metadata_path",
            args.metadata_path,
            "--output_dir",
            str(eval_dir.relative_to(ROOT)),
            "--split",
            args.split,
            "--max_samples",
            args.max_samples,
            "--seed",
            args.seed,
            "--num_inference_steps",
            args.num_inference_steps,
            "--guidance_scale",
            args.guidance_scale,
            "--strength",
            args.strength,
            "--resolution",
            args.resolution,
            "--mixed_precision",
            args.mixed_precision,
            "--prompt",
            args.prompt,
            "--stratify_field",
            args.stratify_field,
            "--overwrite",
            args.overwrite,
        ]
    )
    metric_cmd = [
        sys.executable,
        "scripts/eval_inpaint_outputs.py",
        "--eval_index",
        str((eval_dir / "eval_index.jsonl").relative_to(ROOT)),
        "--output_json",
        str(metrics_json.relative_to(ROOT)),
        "--device",
        args.device,
    ]
    if args.compute_lpips:
        metric_cmd.append("--compute_lpips")
    if args.compute_fid_kid:
        metric_cmd.append("--compute_fid_kid")
    if args.compute_cmmd:
        metric_cmd.append("--compute_cmmd")
    if args.lpips_net:
        metric_cmd.extend(["--lpips_net", args.lpips_net])
    if args.clip_model_name_or_path:
        metric_cmd.extend(["--clip_model_name_or_path", args.clip_model_name_or_path])
    if args.clip_batch_size is not None:
        metric_cmd.extend(["--clip_batch_size", args.clip_batch_size])
    _run(metric_cmd)


def main():
    p = argparse.ArgumentParser(description="Watch LoRA checkpoint snapshots and evaluate them as they appear.")
    p.add_argument("--run_name", required=True)
    p.add_argument("--run_root", required=True)
    p.add_argument("--base_model", default="weights/base/stable-diffusion-inpainting")
    p.add_argument("--data_root", default="data_store/stage1/processed/stage1_building_mix")
    p.add_argument("--metadata_path", default="data_store/stage1/processed/stage1_building_mix/metadata_balanced2500.jsonl")
    p.add_argument("--output_root", default="results/evaluation")
    p.add_argument("--split", default="val")
    p.add_argument("--max_samples", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_inference_steps", type=int, default=30)
    p.add_argument("--guidance_scale", type=float, default=1.0)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--mixed_precision", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--prompt", default="aerial satellite image of buildings")
    p.add_argument("--stratify_field", default="dataset")
    p.add_argument("--device", default="cuda")
    p.add_argument("--compute_lpips", action="store_true")
    p.add_argument("--compute_fid_kid", action="store_true")
    p.add_argument("--compute_cmmd", action="store_true")
    p.add_argument("--lpips_net", default="alex", choices=["alex", "vgg", "squeeze"])
    p.add_argument("--clip_model_name_or_path", default=None)
    p.add_argument("--clip_batch_size", type=int, default=None)
    p.add_argument("--poll_seconds", type=int, default=120)
    p.add_argument("--min_step", type=int, default=0)
    p.add_argument("--stop_step", type=int, default=None)
    p.add_argument("--include_final", action="store_true")
    p.add_argument("--once", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    run_root = _resolve(args.run_root)
    processed = set()
    while True:
        for step, lora_path in _discover_ready_checkpoints(run_root):
            if step < args.min_step:
                continue
            if step in processed:
                continue
            label = str(step)
            _eval_one(args, label, step, lora_path)
            processed.add(step)

        if args.include_final:
            final_path = run_root / "final" / "pytorch_lora_weights.safetensors"
            if final_path.exists() and "final" not in processed:
                final_step = args.stop_step or 0
                _eval_one(args, "final", final_step, final_path)
                processed.add("final")

        if args.once:
            break
        if args.stop_step is not None and args.stop_step in processed:
            if not args.include_final or "final" in processed:
                break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
