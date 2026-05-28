import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_capture(cmd, cwd=None) -> str:
    return subprocess.check_output(cmd, cwd=cwd, text=True).strip()


def parse_args():
    p = argparse.ArgumentParser(description="Verify pinned vendor git repositories")
    p.add_argument("--lock", type=str, default="vendor/VENDOR_REPOS.lock.json")
    p.add_argument("--root", type=str, default=str(ROOT))
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    lock_path = (root / args.lock).resolve()
    if not lock_path.exists():
        raise FileNotFoundError(lock_path)

    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    repos = payload.get("repos", [])
    if not repos:
        raise RuntimeError("no repos in lock file")

    ok = 0
    for entry in repos:
        rel_path = entry["path"]
        expected_commit = entry["commit"]
        expected_repo = entry["repo"]
        abs_path = (root / rel_path).resolve()
        if not abs_path.exists() or not (abs_path / ".git").exists():
            raise SystemExit(f"missing git repo: {abs_path}")

        head = run_capture(["git", "-C", str(abs_path), "rev-parse", "HEAD"])
        if head != expected_commit:
            raise SystemExit(
                f"commit mismatch for {rel_path}: expected={expected_commit} got={head}"
            )

        remote = run_capture(["git", "-C", str(abs_path), "remote", "get-url", "origin"])
        if remote != expected_repo:
            raise SystemExit(
                f"remote mismatch for {rel_path}: expected={expected_repo} got={remote}"
            )

        print(f"[ok] {entry['name']} path={rel_path} commit={head}")
        ok += 1

    print(f"vendor repo lock verified: {ok} repos")


if __name__ == "__main__":
    main()
