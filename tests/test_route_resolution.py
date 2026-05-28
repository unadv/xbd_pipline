def _resolve(train_mode: str, init_mode: str):
    if init_mode == "stage1_lora" and train_mode != "lora":
        raise ValueError("stage1_lora can only be used with lora")
    return f"{init_mode}->{train_mode}"


def test_routes_supported():
    assert _resolve("lora", "base") == "base->lora"
    assert _resolve("full", "base") == "base->full"
    assert _resolve("lora", "stage1_lora") == "stage1_lora->lora"
    assert _resolve("lora", "stage1_full") == "stage1_full->lora"
    assert _resolve("full", "stage1_full") == "stage1_full->full"


def test_invalid_stage1_lora_to_full():
    try:
        _resolve("full", "stage1_lora")
    except ValueError:
        return
    raise AssertionError("expected ValueError")
