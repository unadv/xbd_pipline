import argparse
import hashlib
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Check vendor upstream integrity")
    p.add_argument("--lock", type=str, default="vendor/UPSTREAM.lock")
    p.add_argument("--root", type=str, default=".")
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    lock_path = (root / args.lock).resolve()
    if not lock_path.exists():
        raise FileNotFoundError(lock_path)
    lines = lock_path.read_text(encoding="utf-8").splitlines()
    expected = []
    current = {}
    for line in lines:
        line = line.rstrip()
        if line.strip().startswith("- path:"):
            current = {"path": line.split(":", 1)[1].strip()}
        elif line.strip().startswith("sha256:"):
            current["sha256"] = line.split(":", 1)[1].strip()
            expected.append(current)
            current = {}
    for row in expected:
        p = root / "vendor" / "diffusers_v0_36_0" / row["path"]
        if not p.exists():
            raise SystemExit(f"missing vendor file: {p}")
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != row["sha256"]:
            raise SystemExit(f"sha mismatch: {p} expected={row['sha256']} got={got}")
    print(f"vendor integrity ok: {len(expected)} files")


if __name__ == "__main__":
    main()

