from pathlib import Path
from typing import Tuple


def ensure_output_layout(output_dir: str) -> Tuple[Path, Path, Path]:
    root = Path(output_dir)
    checkpoints = root / "checkpoints"
    logs = root / "logs"
    final = root / "final"
    root.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    final.mkdir(parents=True, exist_ok=True)
    return checkpoints, logs, final


def to_final_dir(output_dir: str) -> Path:
    final_dir = Path(output_dir) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    return final_dir

