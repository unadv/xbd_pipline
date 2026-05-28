import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


BOOLEAN_FLAGS = {"center_crop"}


def parse_args():
    p = argparse.ArgumentParser(description="Launch Stage2 training from a YAML config.")
    p.add_argument("--config", required=True)
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def _to_cli_args(cfg):
    entrypoint = cfg.get("entrypoint", "stages/stage2_inpaint/train_full.py")
    skip = {
        "entrypoint",
        "description",
        "notes",
        "run_id",
        "log_file",
        "env",
    }
    args = [sys.executable, str(ROOT / entrypoint)]
    for key, value in cfg.items():
        if key in skip or value is None:
            continue
        if key in BOOLEAN_FLAGS:
            if bool(value):
                args.append(f"--{key}")
            continue
        args.extend([f"--{key}", str(value)])
    return args


def main():
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    output_dir = cfg.get("output_dir")
    if output_dir:
        out = ROOT / output_dir
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cfg_path, out / "run_config.yaml")

    cmd = _to_cli_args(cfg)
    print(" ".join(cmd), flush=True)
    if args.dry_run:
        return
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))


if __name__ == "__main__":
    main()
