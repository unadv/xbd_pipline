import json
import subprocess
import sys
from pathlib import Path

from common.io import write_jsonl


def _write_rgb(path: Path):
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), (10, 20, 30)).save(path)


def _write_mask(path: Path, value: int):
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (16, 16), value).save(path)


def _mk_pair(root: Path, split: str, sid: str):
    split_root = root / "data_store" / "full" / "stage2" / split
    pre_name = sid.replace("_post_disaster", "_pre_disaster") + ".png"
    post_name = sid + ".png"

    pre_img = split_root / "images" / pre_name
    post_img = split_root / "images" / post_name
    pre_t = split_root / "targets" / (pre_name.replace(".png", "_target.png"))
    post_t = split_root / "targets" / (post_name.replace(".png", "_target.png"))

    _write_rgb(pre_img)
    _write_rgb(post_img)
    _write_mask(pre_t, 1)
    _write_mask(post_t, 2)

    return {
        "pre_image": str(pre_img.relative_to(root)),
        "post_image": str(post_img.relative_to(root)),
        "label_mask": str(post_t.relative_to(root)),
    }


def test_pack_stage3_xview2(tmp_path: Path):
    root = tmp_path

    real_train = _mk_pair(root, "train", "eventA_00000000_post_disaster")
    synthetic_img = root / "data_store" / "full" / "stage3" / "synthetic" / "eventA_syn.png"
    _write_rgb(synthetic_img)

    train_rows = [
        {
            "sample_id": "eventA_00000000_post_disaster",
            "pre_image": real_train["pre_image"],
            "post_image": real_train["post_image"],
            "label_mask": real_train["label_mask"],
            "split": "train",
            "source_type": "real",
            "event_id": "eventA",
            "fewshot_level": "1pct",
            "synth_seed": None,
            "stage2_route": "stage1_full->full",
        },
        {
            "sample_id": "eventA_00000000_post_disaster",
            "pre_image": real_train["pre_image"],
            "post_image": str(synthetic_img.relative_to(root)),
            "label_mask": real_train["label_mask"],
            "split": "train",
            "source_type": "synthetic",
            "event_id": "eventA",
            "fewshot_level": "1pct",
            "synth_seed": 1001,
            "stage2_route": "stage1_full->full",
        },
    ]

    val_pair = _mk_pair(root, "train", "eventB_00000000_post_disaster")
    val_rows = [
        {
            "sample_id": "eventB_00000000_post_disaster",
            "pre_image": val_pair["pre_image"],
            "post_image": val_pair["post_image"],
            "label_mask": val_pair["label_mask"],
            "split": "val",
            "source_type": "real",
            "event_id": "eventB",
            "fewshot_level": "1pct",
            "synth_seed": None,
            "stage2_route": "stage1_full->full",
        }
    ]

    test_pair = _mk_pair(root, "test", "eventC_00000000_post_disaster")
    test_rows = [
        {
            "sample_id": "eventC_00000000_post_disaster",
            "pre_image": test_pair["pre_image"],
            "post_image": test_pair["post_image"],
            "label_mask": test_pair["label_mask"],
            "split": "test",
            "source_type": "real",
            "event_id": "eventC",
            "fewshot_level": "1pct",
            "synth_seed": None,
            "stage2_route": "stage1_full->full",
        }
    ]

    manifest_root = root / "manifests"
    manifest_root.mkdir(parents=True, exist_ok=True)
    train_manifest = manifest_root / "train.jsonl"
    val_manifest = manifest_root / "val.jsonl"
    test_manifest = manifest_root / "test.jsonl"
    write_jsonl(str(train_manifest), train_rows)
    write_jsonl(str(val_manifest), val_rows)
    write_jsonl(str(test_manifest), test_rows)

    out_dir = root / "packed"
    cmd = [
        sys.executable,
        "scripts/pack_stage3_xview2.py",
        "--train_manifest",
        str(train_manifest),
        "--val_manifest",
        str(val_manifest),
        "--test_manifest",
        str(test_manifest),
        "--output_dir",
        str(out_dir),
        "--project_root",
        str(root),
        "--rebuild",
    ]
    subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], check=True)

    summary = json.loads((out_dir / "pack_summary.json").read_text(encoding="utf-8"))
    assert summary["splits"]["train"]["rows"] == 2
    assert (out_dir / "train" / "images").exists()
    assert (out_dir / "train" / "targets").exists()

    train_imgs = sorted((out_dir / "train" / "images").glob("*.png"))
    train_tgts = sorted((out_dir / "train" / "targets").glob("*.png"))
    assert len(train_imgs) == 4
    assert len(train_tgts) == 4
