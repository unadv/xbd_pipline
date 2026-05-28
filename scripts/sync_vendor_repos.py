import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def run(cmd, cwd=None):
    subprocess.run(cmd, cwd=cwd, check=True)


def run_capture(cmd, cwd=None) -> str:
    return subprocess.check_output(cmd, cwd=cwd, text=True).strip()


def parse_args():
    p = argparse.ArgumentParser(description="Clone/fetch pinned vendor repositories")
    p.add_argument("--lock", type=str, default="vendor/VENDOR_REPOS.lock.json")
    p.add_argument("--root", type=str, default=str(ROOT))
    p.add_argument("--update_sync_time", action="store_true")
    return p.parse_args()


def ensure_repo(entry, root: Path):
    repo_url = entry["repo"]
    commit = entry["commit"]
    rel_path = entry["path"]
    abs_path = (root / rel_path).resolve()
    abs_path.parent.mkdir(parents=True, exist_ok=True)

    if abs_path.exists() and not (abs_path / ".git").exists():
        raise RuntimeError(f"path exists but not git repo: {abs_path}")

    if not abs_path.exists():
        run(["git", "clone", repo_url, str(abs_path)])
    else:
        run(["git", "-C", str(abs_path), "fetch", "--tags", "origin"])

    run(["git", "-C", str(abs_path), "checkout", "--detach", commit])
    run(["git", "-C", str(abs_path), "submodule", "update", "--init", "--recursive"])

    head = run_capture(["git", "-C", str(abs_path), "rev-parse", "HEAD"])
    if head != commit:
        raise RuntimeError(f"commit mismatch for {rel_path}: expected={commit} got={head}")

    remote = run_capture(["git", "-C", str(abs_path), "remote", "get-url", "origin"])
    print(f"[ok] {entry['name']} -> {rel_path} @ {head}")
    print(f"     origin={remote}")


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

    for entry in repos:
        ensure_repo(entry, root)

    if args.update_sync_time:
        synced_at = utc_now()
        for entry in repos:
            entry["last_synced_at_utc"] = synced_at
        payload["last_synced_all_at_utc"] = synced_at
        lock_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"updated sync timestamp in lock: {lock_path}")

    print(f"vendor sync done: {len(repos)} repos")


if __name__ == "__main__":
    main()
