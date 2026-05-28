import json
from pathlib import Path
from typing import Dict, Iterable, List


def read_jsonl(path: str) -> List[Dict]:
    out: List[Dict] = []
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"jsonl file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def write_jsonl(path: str, rows: Iterable[Dict]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n

