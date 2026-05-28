import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl


def parse_args():
    p = argparse.ArgumentParser(description="Build a simple current Stage3 real+synth mixed manifest.")
    p.add_argument("--train_real", required=True)
    p.add_argument("--synthetic_index", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--stage2_route", required=True)
    p.add_argument("--ratio", type=float, default=1.0)
    return p.parse_args()


def main():
    args = parse_args()
    real_rows = read_jsonl(args.train_real)
    synth_rows = [
        r for r in read_jsonl(args.synthetic_index)
        if r.get("stage2_route") == args.stage2_route and r.get("split") == "train"
    ]
    synth_by_id = {r["sample_id"]: r for r in synth_rows}
    target = int(round(len(real_rows) * args.ratio))
    selected = []
    for row in real_rows:
        synth = synth_by_id.get(row["sample_id"])
        if synth:
            selected.append(synth)
        if len(selected) >= target:
            break
    if len(selected) < target:
        raise RuntimeError(f"not enough synthetic rows: selected={len(selected)} target={target}")
    mixed = list(real_rows) + selected[:target]
    out = Path(args.output)
    write_jsonl(str(out), mixed)
    summary = {
        "train_real": len(real_rows),
        "train_synthetic": len(selected[:target]),
        "train_total": len(mixed),
        "stage2_route": args.stage2_route,
        "ratio": args.ratio,
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
