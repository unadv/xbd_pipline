import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return data


def run(cmd):
    print(" ".join(str(x) for x in cmd), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=str(ROOT), check=True)


def write_yaml(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def main():
    parser = argparse.ArgumentParser(description="Evaluate SpaceNet2 val414 on a list of full-UNet checkpoints.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = load_config(cfg_path)

    run_root = ROOT / cfg["run_root"]
    export_root = run_root / "exports"
    export_root.mkdir(parents=True, exist_ok=True)
    eval_config_dir = ROOT / "configs" / "evaluation"

    steps = [int(x) for x in cfg["steps"]]
    for step in steps:
        checkpoint_state = run_root / "checkpoints" / f"checkpoint-{step}" / "pytorch_model.bin"
        if not checkpoint_state.exists():
            raise FileNotFoundError(checkpoint_state)

        unet_dir = export_root / f"unet_checkpoint_{step}"
        if not (unet_dir / "config.json").exists():
            run(
                [
                    sys.executable,
                    "scripts/export_unet_state_dict_checkpoint.py",
                    "--base_model",
                    cfg["base_model"],
                    "--checkpoint_state",
                    str(checkpoint_state.relative_to(ROOT)),
                    "--output_dir",
                    str(unet_dir.relative_to(ROOT)),
                ]
            )

        output_dir = Path("results/evaluation") / f"spacenet2_full_unet_{step}_val414"
        gen_cfg = {
            "base_model": cfg["base_model"],
            "stage2_full_unet_path": str(unet_dir.relative_to(ROOT)),
            "data_root": cfg["data_root"],
            "metadata_path": cfg["metadata_path"],
            "output_dir": str(output_dir),
            "split": cfg["split"],
            "max_samples": cfg["max_samples"],
            "seed": cfg["seed"],
            "num_inference_steps": cfg["num_inference_steps"],
            "guidance_scale": cfg["guidance_scale"],
            "strength": cfg["strength"],
            "resolution": cfg["resolution"],
            "mixed_precision": cfg["mixed_precision"],
            "prompt": cfg["prompt"],
            "stratify_field": cfg["stratify_field"],
            "overwrite": cfg["overwrite"],
        }
        gen_cfg_path = eval_config_dir / f"spacenet2_full_unet_{step}_val414_eval_generate.yaml"
        write_yaml(gen_cfg_path, gen_cfg)
        run([sys.executable, "scripts/generate_stage2_inpaint_eval_outputs.py", "--config", str(gen_cfg_path.relative_to(ROOT))])

        metrics_cfg = {
            "eval_index": str(output_dir / "eval_index.jsonl"),
            "output_json": str(output_dir / "metrics.json"),
            "crop_pad": cfg["crop_pad"],
            "crop_min_size": cfg["crop_min_size"],
            "compute_lpips": cfg["compute_lpips"],
            "compute_fid_kid": cfg["compute_fid_kid"],
            "compute_cmmd": cfg["compute_cmmd"],
            "include_rows": cfg["include_rows"],
            "device": cfg["device"],
            "lpips_net": cfg["lpips_net"],
            "clip_model_name_or_path": cfg["clip_model_name_or_path"],
            "clip_batch_size": cfg["clip_batch_size"],
            "cmmd_sigmas": cfg["cmmd_sigmas"],
        }
        metrics_cfg_path = eval_config_dir / f"spacenet2_full_unet_{step}_val414_eval_metrics.yaml"
        write_yaml(metrics_cfg_path, metrics_cfg)
        run([sys.executable, "scripts/eval_inpaint_outputs.py", "--config", str(metrics_cfg_path.relative_to(ROOT))])

        contact_path = output_dir / "contact_sheet_4panels_no_target.png"
        contact_cmd = [
            sys.executable,
            "scripts/make_spacenet2_contact_sheet.py",
            "--panel_dir",
            str(output_dir / "panels"),
            "--output",
            str(contact_path),
            "--count",
            str(cfg["contact_sheet_count"]),
            "--cols",
            str(cfg["contact_sheet_cols"]),
            "--thumb_width",
            str(cfg["contact_sheet_thumb_width"]),
        ]
        if cfg.get("drop_target_col", True):
            contact_cmd.append("--drop_target_col")
        run(contact_cmd)

        if cfg.get("delete_export_after_eval", False):
            shutil.rmtree(unet_dir, ignore_errors=True)
            print(f"deleted {unet_dir.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
