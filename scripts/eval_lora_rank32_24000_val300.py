import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\anaconda3\python.exe")
RUN_NAME = "lora_stage1_mix_rank32_balanced2500_24000steps"
CONFIG = "configs/stage2/pretrain/lora_stage1_mix_rank32_balanced2500_24000steps.yaml"
OUTPUT_DIR = "output/stage2/pretrain/lora_rank_sweep/stage1_mix_balanced2500_rank32_24000steps"
CURVE_DIR = f"results/training_curves/{RUN_NAME}"
EVAL_DIR = f"results/evaluation/{RUN_NAME}_final_val300"
REPORT_PATH = f"docs/experiments/{RUN_NAME}.md"
LOG_DIR = ROOT / "logs" / "evaluation"
LOG_PATH = LOG_DIR / f"{RUN_NAME}_orchestrator.log"


def run(cmd):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(map(str, cmd)) + "\n")
        log.flush()
        proc = subprocess.Popen(
            [str(c) for c in cmd],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        rc = proc.wait()
        if rc != 0:
            raise SystemExit(rc)


def main():
    for path in [Path(CURVE_DIR), Path(EVAL_DIR), Path(REPORT_PATH).parent]:
        (ROOT / path).mkdir(parents=True, exist_ok=True)

    run(
        [
            PYTHON,
            "scripts/plot_tensorboard_scalars.py",
            "--log_dir",
            f"{OUTPUT_DIR}/logs",
            "--tag",
            "loss",
            "--output_dir",
            CURVE_DIR,
            "--name",
            "loss",
            "--smooth",
            "50",
        ]
    )
    run(
        [
            PYTHON,
            "scripts/plot_tensorboard_scalars.py",
            "--log_dir",
            f"{OUTPUT_DIR}/logs",
            "--tag",
            "lr",
            "--output_dir",
            CURVE_DIR,
            "--name",
            "lr",
            "--smooth",
            "1",
        ]
    )
    run(
        [
            PYTHON,
            "scripts/generate_stage2_inpaint_eval_outputs.py",
            "--base_model",
            "weights/base/stable-diffusion-inpainting",
            "--stage2_lora_path",
            f"{OUTPUT_DIR}/final/pytorch_lora_weights.safetensors",
            "--data_root",
            "data_store/stage1/processed/stage1_building_mix",
            "--metadata_path",
            "data_store/stage1/processed/stage1_building_mix/metadata_balanced2500.jsonl",
            "--output_dir",
            EVAL_DIR,
            "--split",
            "val",
            "--max_samples",
            "300",
            "--seed",
            "42",
            "--num_inference_steps",
            "30",
            "--guidance_scale",
            "1.0",
            "--strength",
            "1.0",
            "--resolution",
            "512",
            "--mixed_precision",
            "fp16",
            "--prompt",
            "aerial satellite image of buildings",
            "--stratify_field",
            "dataset",
            "--overwrite",
            "true",
        ]
    )
    run(
        [
            PYTHON,
            "scripts/eval_inpaint_outputs.py",
            "--eval_index",
            f"{EVAL_DIR}/eval_index.jsonl",
            "--output_json",
            f"{EVAL_DIR}/metrics.json",
            "--device",
            "cuda",
        ]
    )
    run(
        [
            PYTHON,
            "scripts/write_lora_experiment_report.py",
            "--run_name",
            RUN_NAME,
            "--config",
            CONFIG,
            "--output_dir",
            OUTPUT_DIR,
            "--curve_dir",
            CURVE_DIR,
            "--eval_dir",
            EVAL_DIR,
            "--report_path",
            REPORT_PATH,
        ]
    )


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        print(f"warning: running with {sys.executable}, expected {PYTHON}", flush=True)
    main()
