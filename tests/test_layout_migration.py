import json
import subprocess
import sys
from pathlib import Path


def _touch(path: Path, text: str = "x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_migrate_layout(tmp_path: Path):
    root = tmp_path

    _touch(root / "output_full_4000" / "stage1-t2i-full" / "final" / "model.bin")
    _touch(root / "output_stage3" / "1pct_seed42_real_only" / "final" / "model.bin")
    _touch(root / "results_stage3" / "1pct_seed42_real_only" / "metrics.json", "{}")
    _touch(root / "logs_stage3" / "fullflow_stage3.log", "ok")
    _touch(root / "data_store_full" / "stage1" / "train" / "metadata.jsonl", "{}\n")

    report = root / "migration_report.json"
    cmd = [
        sys.executable,
        "scripts/migrate_layout.py",
        "--project_root",
        str(root),
        "--report_path",
        str(report),
    ]
    subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], check=True)

    assert (root / "output" / "stage1" / "full_4000" / "stage1-t2i-full" / "final" / "model.bin").exists()
    assert (root / "output" / "stage3" / "stage3_changeos_ablation_v1" / "1pct_seed42_real_only").exists()
    assert (root / "data_store" / "full" / "stage1" / "train" / "metadata.jsonl").exists()

    assert (root / "output_full_4000").is_symlink()
    assert (root / "output_stage3").is_symlink()
    assert (root / "data_store_full").is_symlink()

    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["summary"]["moved"] > 0
    assert payload["summary"]["errors"] == 0
