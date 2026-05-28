import argparse
import json
from pathlib import Path
from typing import Dict

import torch


DEFAULT_DROP_PREFIXES = (
    "head.dam_cls.cls.",
    "head.loc_cls.cls.",
)


def _state_dict(payload):
    if isinstance(payload, torch.jit.ScriptModule):
        return payload.state_dict(), ""
    if isinstance(payload, dict) and isinstance(payload.get("model"), dict):
        return payload["model"], "model"
    if isinstance(payload, dict) and isinstance(payload.get("model_state_dict"), dict):
        return payload["model_state_dict"], "model_state_dict"
    if isinstance(payload, dict):
        return payload, ""
    raise ValueError(f"unsupported checkpoint payload type: {type(payload)!r}")


def parse_args():
    p = argparse.ArgumentParser(description="Prepare a ChangeOS initialization checkpoint.")
    p.add_argument("--src", required=True, help="Source .pth checkpoint.")
    p.add_argument("--dst", required=True, help="Destination .pth checkpoint.")
    p.add_argument(
        "--drop_prefix",
        action="append",
        default=[],
        help="State-dict key prefix to drop. Can be repeated.",
    )
    p.add_argument(
        "--drop_default_heads",
        action="store_true",
        help="Drop default loc/damage classifier weights for class-count changes.",
    )
    p.add_argument(
        "--keep_wrapper",
        action="store_true",
        help="Keep the original checkpoint wrapper if it had a model/model_state_dict key.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    if not src.exists():
        raise FileNotFoundError(src)

    if src.suffix == ".pt":
        try:
            payload = torch.jit.load(str(src), map_location="cpu")
        except RuntimeError:
            payload = torch.load(src, map_location="cpu", weights_only=False)
    else:
        payload = torch.load(src, map_location="cpu", weights_only=False)
    model_state, state_key = _state_dict(payload)

    prefixes = list(args.drop_prefix)
    if args.drop_default_heads:
        prefixes.extend(DEFAULT_DROP_PREFIXES)

    removed: Dict[str, str] = {}
    if prefixes:
        for key in list(model_state.keys()):
            matched = next((prefix for prefix in prefixes if key.startswith(prefix)), None)
            if matched is not None:
                removed[key] = matched
                model_state.pop(key)

    if args.keep_wrapper and state_key:
        payload[state_key] = model_state
        out_payload = payload
    else:
        # EVER GLOBAL.weight.path expects a raw model state_dict.
        out_payload = model_state

    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, dst)

    summary = {
        "src": str(src),
        "dst": str(dst),
        "state_key": state_key or "raw_state_dict",
        "drop_prefixes": prefixes,
        "removed_keys": sorted(removed),
        "remaining_keys": len(model_state),
    }
    summary_path = dst.with_suffix(dst.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
