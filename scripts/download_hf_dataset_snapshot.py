import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a Hugging Face dataset snapshot to a local directory.")
    parser.add_argument("--repo_id", required=True)
    parser.add_argument("--local_dir", required=True)
    parser.add_argument("--repo_type", default="dataset")
    parser.add_argument("--max_workers", type=int, default=2)
    args = parser.parse_args()

    local_dir = Path(args.local_dir).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
        max_workers=args.max_workers,
    )
    print(path)


if __name__ == "__main__":
    main()
