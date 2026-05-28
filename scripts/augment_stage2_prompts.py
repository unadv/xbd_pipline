import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl


DEFAULT_DAMAGE_DESC = {
    "no_damage": "intact rooftops, no damage, no debris",
    "minor_damage": "minor roof damage, light debris",
    "major_damage": "major roof collapse, heavy debris",
    "destroyed": "collapsed structures, severe debris",
    "unknown": "building damage",
}


def parse_args():
    p = argparse.ArgumentParser(description="Augment stage2 prompts with disaster type and VLM building labels.")
    p.add_argument("--metadata_in", type=str, required=True)
    p.add_argument("--metadata_out", type=str, default=None)
    p.add_argument("--vlm_predictions", type=str, default=None)
    p.add_argument("--vlm_key", type=str, default="file_name")
    p.add_argument("--vlm_label_key", type=str, default=None)
    p.add_argument("--vlm_conf_key", type=str, default=None)
    p.add_argument("--match_key", type=str, default=None, help="Key in metadata to match VLM predictions.")
    p.add_argument("--min_conf", type=float, default=0.6)
    p.add_argument("--building_type_dropout", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--unknown_labels", type=str, default="unknown,Unknown,UNK")
    p.add_argument("--allow_other_labels", action="store_true")
    p.add_argument("--damage_desc_map", type=str, default=None, help="Optional JSON/JSONL mapping.")
    p.add_argument("--disaster_from", type=str, default="target_image")
    p.add_argument("--pre_suffix", type=str, default="_pre_disaster")
    p.add_argument("--post_suffix", type=str, default="_post_disaster")
    return p.parse_args()


def _parse_disaster_type(name: str, pre_suffix: str, post_suffix: str) -> Optional[str]:
    stem = Path(name).stem
    if "__" in stem:
        stem = stem.split("__", 1)[0]
    if stem.endswith(pre_suffix):
        stem = stem[: -len(pre_suffix)]
    elif stem.endswith(post_suffix):
        stem = stem[: -len(post_suffix)]
    if stem.endswith("_target"):
        stem = stem[: -len("_target")]
    if "_" in stem:
        stem = stem.rsplit("_", 1)[0]
    stem = stem.replace("-", " ").strip()
    return stem or None


def _load_damage_desc_map(path: Optional[str]) -> Dict[str, str]:
    if not path:
        return dict(DEFAULT_DAMAGE_DESC)
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"damage desc map not found: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except Exception:
        pass
    out = dict(DEFAULT_DAMAGE_DESC)
    for row in read_jsonl(str(p)):
        label = row.get("label")
        desc = row.get("desc") or row.get("prompt")
        if label and desc:
            out[str(label)] = str(desc)
    return out


def _infer_label_key(row: Dict) -> Optional[str]:
    for k in ("label", "category", "building_type"):
        if k in row:
            return k
    return None


def _infer_conf_key(row: Dict) -> Optional[str]:
    for k in ("confidence", "score", "prob"):
        if k in row:
            return k
    return None


def _normalize_building_label(label: str, unknown_values: Tuple[str, ...], allow_other: bool) -> Optional[str]:
    if not label:
        return None
    s = str(label).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    s_lower = s.lower().strip()
    if s_lower in unknown_values:
        return None
    mapping = {
        "concrete flat roof": "concrete flat roof",
        "pitched residential roof": "pitched residential roof",
        "metal industrial roof": "metal industrial roof",
    }
    for key, val in mapping.items():
        if s_lower == key:
            return val
    for key, val in mapping.items():
        if key in s_lower:
            return val
    return s_lower if allow_other else None


def _build_prompt(building_type: Optional[str], disaster_type: Optional[str], damage_desc: Optional[str]) -> str:
    building_phrase = "building" if not building_type else f"{building_type} building"
    tail = []
    if disaster_type:
        tail.append(f"after {disaster_type}")
    if damage_desc:
        tail.append(damage_desc)
    tail.append("top-down nadir view")
    return f"high-resolution satellite image of {building_phrase}, " + ", ".join(tail)


def main():
    args = parse_args()
    rows = read_jsonl(args.metadata_in)
    if not rows:
        raise SystemExit(f"no rows found in metadata: {args.metadata_in}")

    damage_desc_map = _load_damage_desc_map(args.damage_desc_map)

    preds = {}
    if args.vlm_predictions:
        pred_rows = read_jsonl(args.vlm_predictions)
        for row in pred_rows:
            key = row.get(args.vlm_key)
            if not key:
                continue
            label_key = args.vlm_label_key or _infer_label_key(row)
            conf_key = args.vlm_conf_key or _infer_conf_key(row)
            label_val = row.get(label_key) if label_key else None
            conf_val = row.get(conf_key) if conf_key else None
            preds[str(key)] = {"label": label_val, "conf": conf_val}

    rng = random.Random(args.seed)
    unknown_values = tuple(v.strip().lower() for v in args.unknown_labels.split(",") if v.strip())

    out_rows = []
    for row in rows:
        disaster_type = row.get("disaster_type")
        if not disaster_type:
            src = row.get(args.disaster_from, "")
            disaster_type = _parse_disaster_type(str(src), args.pre_suffix, args.post_suffix)
            if disaster_type:
                row["disaster_type"] = disaster_type

        damage_label = row.get("damage_label", "unknown")
        damage_desc = damage_desc_map.get(str(damage_label), damage_desc_map.get("unknown"))

        match_key = args.match_key
        key_val = None
        if match_key:
            key_val = row.get(match_key)
        if key_val is None:
            key_val = row.get("vlm_key") or row.get("condition_image") or row.get("target_image")

        building_type_raw = None
        building_type_conf = None
        building_type = None
        if key_val is not None:
            pred = preds.get(str(key_val))
            if pred:
                building_type_raw = pred.get("label")
                building_type_conf = pred.get("conf")
                if building_type_conf is None:
                    conf_ok = True
                else:
                    try:
                        conf_ok = float(building_type_conf) >= args.min_conf
                    except Exception:
                        conf_ok = False
                normalized = _normalize_building_label(
                    building_type_raw, unknown_values=unknown_values, allow_other=args.allow_other_labels
                )
                if conf_ok and normalized:
                    building_type = normalized

        dropped = False
        if building_type and args.building_type_dropout > 0.0:
            if rng.random() < args.building_type_dropout:
                building_type = None
                dropped = True

        row["building_type_raw"] = building_type_raw
        if building_type_conf is not None:
            row["building_type_conf"] = building_type_conf
        row["building_type"] = building_type
        row["building_type_used"] = bool(building_type)
        row["building_type_dropped"] = dropped

        row["prompt"] = _build_prompt(building_type, disaster_type, damage_desc)
        out_rows.append(row)

    out_path = args.metadata_out
    if not out_path:
        p = Path(args.metadata_in)
        out_path = str(p.with_name(p.stem + "_prompt.jsonl"))

    n = write_jsonl(out_path, out_rows)
    print(f"metadata written: {out_path} ({n} rows)")


if __name__ == "__main__":
    main()
