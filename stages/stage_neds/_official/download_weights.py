#!/usr/bin/env python3
"""后台下载 NeDS controlnet(门控) + SD2.1 底座,镜像优先、断点续传、失败回退直连。"""
import os, sys, time

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from huggingface_hub import snapshot_download

ROOT = "/media/csudxy504/zl/xbd_pipeline_v4"
JOBS = [
    dict(repo="EVER-Z/NeDS",
         allow=["nds_v1_tier3_512_diffusers_bf16/*"],
         local_dir=f"{ROOT}/weights/neds",
         name="NeDS-controlnet-bf16"),
    dict(repo="sd2-community/stable-diffusion-2-1",
         allow=None,
         local_dir=f"{ROOT}/weights/base/stable-diffusion-2-1",
         name="SD2.1-base"),
]
ENDPOINTS = ["https://hf-mirror.com", "https://huggingface.co"]  # 镜像优先,失败回退直连


def fetch(job):
    for ep in ENDPOINTS:
        os.environ["HF_ENDPOINT"] = ep
        for attempt in range(1, 6):
            try:
                print(f"[{time.strftime('%H:%M:%S')}] {job['name']} via {ep} (try {attempt})", flush=True)
                p = snapshot_download(
                    job["repo"],
                    allow_patterns=job["allow"],
                    local_dir=job["local_dir"],
                    max_workers=4,
                )
                print(f"[OK] {job['name']} -> {p}", flush=True)
                return True
            except Exception as e:
                print(f"  FAIL {job['name']} {type(e).__name__}: {str(e)[:160]}", flush=True)
                time.sleep(5)
        print(f"  switch endpoint for {job['name']}", flush=True)
    print(f"[GIVEUP] {job['name']}", flush=True)
    return False


if __name__ == "__main__":
    ok = True
    for j in JOBS:
        ok = fetch(j) and ok
    print("=== ALL DONE ===" if ok else "=== SOME FAILED ===", flush=True)
    sys.exit(0 if ok else 1)
