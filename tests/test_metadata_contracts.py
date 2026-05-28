from pathlib import Path

from common.io import read_jsonl


def test_stage1_contract():
    p = Path("data_store/stage1/train/metadata.jsonl")
    if not p.exists():
        return
    rows = read_jsonl(str(p))
    for row in rows[:100]:
        assert "file_name" in row
        assert "text" in row


def test_stage2_contract():
    p = Path("data_store/stage2/train/metadata.jsonl")
    if not p.exists():
        return
    rows = read_jsonl(str(p))
    for row in rows[:100]:
        assert "condition_image" in row
        assert "target_image" in row
        assert "mask" in row
        assert "prompt" in row
        assert "target_composite" in row

