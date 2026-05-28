import json
from pathlib import Path
from typing import Dict, Optional

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file


def _load_state_dict(path: Path) -> Dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        return load_file(str(path), device="cpu")
    return torch.load(str(path), map_location="cpu")


def _find_weight_file(root: Path, candidates):
    for rel in candidates:
        p = root / rel
        if p.exists():
            return p
    return None


def _load_component_state_dict(weights_root: str, component: str) -> Optional[Dict[str, torch.Tensor]]:
    root = Path(weights_root)
    if root.is_file():
        return _load_state_dict(root)
    candidates = [
        Path("final") / component / "diffusion_pytorch_model.safetensors",
        Path("final") / component / "diffusion_pytorch_model.bin",
        Path("final") / component / "pytorch_model.bin",
        Path("final") / component / "model.safetensors",
        Path(component) / "diffusion_pytorch_model.safetensors",
        Path(component) / "diffusion_pytorch_model.bin",
        Path(component) / "pytorch_model.bin",
        Path(component) / "model.safetensors",
    ]
    file_path = _find_weight_file(root, candidates)
    if file_path is None:
        return None
    return _load_state_dict(file_path)


def _adapt_conv_in(unet, state_dict: Dict[str, torch.Tensor], report: Dict) -> Dict[str, torch.Tensor]:
    key = "conv_in.weight"
    if key not in state_dict:
        return state_dict
    src = state_dict[key]
    tgt = unet.state_dict()[key]
    if src.shape == tgt.shape:
        return state_dict
    if src.ndim != 4 or tgt.ndim != 4:
        report["adapted_keys"].append({"key": key, "reason": "non_4d_weight"})
        return state_dict
    if src.shape[0] != tgt.shape[0] or src.shape[2:] != tgt.shape[2:]:
        report["adapted_keys"].append({"key": key, "reason": "incompatible_spatial_or_out_channels"})
        return state_dict
    patched = tgt.clone()
    common = min(src.shape[1], tgt.shape[1])
    patched[:, :common] = src[:, :common]
    if src.shape[1] == 4 and tgt.shape[1] == 9:
        patched[:, 5:9] = src[:, :4]
    state_dict[key] = patched
    report["adapted_keys"].append({"key": key, "from": list(src.shape), "to": list(tgt.shape)})
    return state_dict


def load_stage1_full_into_stage2(unet, text_encoder, stage1_weights_path: str, strict_load: bool = False) -> Dict:
    report = {
        "mode": "stage1_full",
        "weights_path": stage1_weights_path,
        "loaded_components": [],
        "missing_keys": {},
        "unexpected_keys": {},
        "adapted_keys": [],
    }

    unet_state = _load_component_state_dict(stage1_weights_path, "unet")
    if unet_state is not None:
        unet_state = _adapt_conv_in(unet, unet_state, report)
        missing, unexpected = unet.load_state_dict(unet_state, strict=strict_load)
        report["loaded_components"].append("unet")
        report["missing_keys"]["unet"] = list(missing)
        report["unexpected_keys"]["unet"] = list(unexpected)
    else:
        report["missing_keys"]["unet"] = ["stage1_unet_state_not_found"]
        report["unexpected_keys"]["unet"] = []

    text_state = _load_component_state_dict(stage1_weights_path, "text_encoder")
    if text_state is not None:
        missing, unexpected = text_encoder.load_state_dict(text_state, strict=strict_load)
        report["loaded_components"].append("text_encoder")
        report["missing_keys"]["text_encoder"] = list(missing)
        report["unexpected_keys"]["text_encoder"] = list(unexpected)
    else:
        report["missing_keys"]["text_encoder"] = ["stage1_text_encoder_state_not_found"]
        report["unexpected_keys"]["text_encoder"] = []

    return report


def load_stage1_lora_into_unet(unet, stage1_lora_path: str) -> Dict:
    root = Path(stage1_lora_path)
    report = {
        "mode": "stage1_lora",
        "weights_path": stage1_lora_path,
        "loaded_key_count": 0,
        "status": "not_loaded",
    }
    candidates = [
        root / "final" / "pytorch_lora_weights.safetensors",
        root / "pytorch_lora_weights.safetensors",
        root / "final" / "adapter_model.safetensors",
        root / "adapter_model.safetensors",
    ]
    lora_file = next((p for p in candidates if p.exists()), None)
    if lora_file is None:
        report["status"] = "lora_file_not_found"
        return report

    raw = load_file(str(lora_file), device="cpu")
    mapped = {}
    for k, v in raw.items():
        if k.startswith("unet."):
            mapped[k[len("unet."):]] = v
        else:
            mapped[k] = v
    set_peft_model_state_dict(unet, mapped, adapter_name="default")
    report["status"] = "loaded"
    report["loaded_key_count"] = len(mapped)
    report["lora_file"] = str(lora_file)
    return report


def save_load_report(report: Dict, output_dir: str):
    path = Path(output_dir) / "load_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

