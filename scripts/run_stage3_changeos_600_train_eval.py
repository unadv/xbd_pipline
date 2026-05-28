import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PY = r"D:\anaconda3\python.exe"
RUN_ID = "stage3_changeos_600_real_vs_synth_20260527"
MILESTONES = "500,1000,1500,2000"


def run_step(name, cmd, log_dir):
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"
    with log_path.open("a", encoding="utf-8", errors="replace") as f:
        f.write(f"\n===== START {name} =====\n")
        f.write(" ".join(str(x) for x in cmd) + "\n")
        f.flush()
        p = subprocess.run(
            cmd,
            cwd=ROOT,
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
        )
        f.write(f"\n===== DONE {name} exit={p.returncode} =====\n")
    if p.returncode != 0:
        raise SystemExit(f"{name} failed, see {log_path}")
    return log_path


def train_cmd(pack_root, out_dir):
    return [
        PY,
        "stages/stage3_changeos/train.py",
        "--config_path",
        "configs/stage3/changeos_xview2_fewshot_r50.py",
        "--train_dataset_dir",
        str(pack_root / "train"),
        "--model_dir",
        str(out_dir),
        "--python_bin",
        PY,
        "--trainer",
        "local",
        "--mixed_precision",
        "fp16",
        "--seed",
        "42",
        "--milestones",
        MILESTONES,
        "--batch_size",
        "4",
        "--num_workers",
        "0",
        "--init_source",
        "xbd_pretrained",
        "--init_checkpoint",
        "weights/changeos/changeos_r50_official_v0.2_state_dict.pth",
        "--skip_existing",
    ]


def eval_select_cmd(pack_root, out_dir, result_dir):
    return [
        PY,
        "stages/stage3_changeos/eval_xview2.py",
        "--dataset_dir",
        str(pack_root / "val"),
        "--model_dir",
        str(out_dir),
        "--candidate_steps",
        MILESTONES,
        "--split",
        "val",
        "--inference_mode",
        "object",
        "--output_json",
        str(result_dir / "checkpoint_selection.json"),
    ]


def eval_test_cmd(pack_root, checkpoint, result_dir, experiment_id, setting, synth_ratio):
    return [
        PY,
        "stages/stage3_changeos/eval_xview2.py",
        "--dataset_dir",
        str(pack_root / "test"),
        "--checkpoint",
        str(checkpoint),
        "--split",
        "test",
        "--inference_mode",
        "object",
        "--experiment_id",
        experiment_id,
        "--fewshot_level",
        "600",
        "--seed",
        "42",
        "--setting",
        setting,
        "--synth_ratio",
        synth_ratio,
        "--output_json",
        str(result_dir / "metrics.json"),
    ]


def best_checkpoint(result_dir):
    path = result_dir / "checkpoint_selection.json"
    obj = json.loads(path.read_text(encoding="utf-8"))
    return Path(obj["best"]["checkpoint"])


def main():
    pack_base = ROOT / "data_store/stage3/xview2_packs" / RUN_ID
    out_base = ROOT / "output/stage3/changeos" / RUN_ID
    res_base = ROOT / "results/stage3/changeos" / RUN_ID
    log_dir = ROOT / "logs/stage3/changeos" / RUN_ID

    experiments = [
        ("real_only", "600_real_only", "real_only", "0.0"),
        ("real_synth", "600_real_synth_ratio1", "real_synth", "1.0"),
    ]
    for pack_name, exp_id, setting, ratio in experiments:
        pack_root = pack_base / pack_name
        out_dir = out_base / pack_name
        result_dir = res_base / pack_name
        result_dir.mkdir(parents=True, exist_ok=True)
        run_step(f"train_{pack_name}", train_cmd(pack_root, out_dir), log_dir)
        run_step(f"eval_select_{pack_name}", eval_select_cmd(pack_root, out_dir, result_dir), log_dir)
        ckpt = best_checkpoint(result_dir)
        run_step(
            f"eval_test_{pack_name}",
            eval_test_cmd(pack_root, ckpt, result_dir, exp_id, setting, ratio),
            log_dir,
        )

    run_step(
        "summarize",
        [
            PY,
            "scripts/summarize_stage3_results.py",
            "--results_root",
            str(res_base),
            "--output_json",
            str(res_base / "summary.json"),
            "--output_md",
            str(res_base / "summary.md"),
        ],
        log_dir,
    )
    print(f"done: {res_base}")


if __name__ == "__main__":
    main()
