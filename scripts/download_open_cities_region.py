import argparse
import json
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import requests


def download(url: str, out_path: Path, retries: int = 5) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        return
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    last_error = None

    for attempt in range(1, retries + 1):
        existing = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "xbd-pipeline-open-cities-downloader"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        try:
            with requests.get(url, stream=True, timeout=(30, 120), headers=headers) as r:
                if existing > 0 and r.status_code == 200:
                    # Server ignored Range; restart cleanly rather than appending duplicate bytes.
                    existing = 0
                    mode = "wb"
                elif existing > 0 and r.status_code == 206:
                    mode = "ab"
                elif r.status_code == 416 and existing > 0:
                    tmp.replace(out_path)
                    return
                else:
                    mode = "wb"
                r.raise_for_status()

                with tmp.open(mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

            tmp.replace(out_path)
            return
        except requests.RequestException as exc:
            last_error = exc
            if attempt == retries:
                break
            wait_s = min(60, 5 * attempt)
            print(
                f"retry {attempt}/{retries} after download error for {out_path.name}: {exc}; "
                f"sleep {wait_s}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait_s)

    raise RuntimeError(f"failed to download {url} -> {out_path}: {last_error}")


def fetch_json(url: str):
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.json()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Open Cities region STAC assets.")
    parser.add_argument("--base_url", default="https://data.source.coop/open-cities/ai-challenge/")
    parser.add_argument("--tier", action="append", default=None)
    parser.add_argument("--region", default="znz")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    out_root = Path(args.out_dir).resolve()
    tiers = args.tier or ["train_tier_1", "train_tier_2"]
    for tier in tiers:
        collection_url = urljoin(args.base_url, f"{tier}/{args.region}/collection.json")
        collection = fetch_json(collection_url)
        download(collection_url, out_root / tier / args.region / "collection.json")
        item_links = [link["href"] for link in collection.get("links", []) if link.get("rel") == "item"]
        print(f"{tier}/{args.region}: {len(item_links)} item links", flush=True)
        for idx, href in enumerate(item_links, 1):
            item_url = urljoin(collection_url, href)
            item = fetch_json(item_url)
            rel_parts = href.split("/")
            item_dir = out_root / tier / args.region / rel_parts[0]
            download(item_url, item_dir / rel_parts[-1])
            for asset in item.get("assets", {}).values():
                asset_url = urljoin(item_url, asset["href"])
                asset_name = asset["href"].split("/")[-1]
                download(asset_url, item_dir / asset_name)
            print(f"{tier}/{args.region}: {idx}/{len(item_links)} {href}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
