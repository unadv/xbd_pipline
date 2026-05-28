import argparse
import base64
import json
import mimetypes
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io import read_jsonl


DAMAGE_INSTRUCTIONS = (
    "You are generating training prompts for satellite building inpainting. "
    "Each sample contains a pre-disaster crop, a post-disaster crop, and a binary mask for the main building. "
    "Return only compact JSON with keys: "
    "prompt, building_type, roof_material, roof_color, damage_desc, scene_notes. "
    "The prompt must be a single concise lowercase sentence fragment suitable for diffusion training, "
    "begin exactly with 'top-down nadir satellite view of', "
    "describe only the masked primary building and its immediate visible context, "
    "include top-down nadir satellite view, "
    "do not end the prompt with punctuation, "
    "never mention masks, annotations, boxes, or the fact that this is an image, "
    "and avoid hallucinating uncertain details."
)

INTACT_INSTRUCTIONS = (
    "You are generating training prompts for intact satellite building inpainting. "
    "Each sample contains a pre-disaster crop and a binary mask for the main building. "
    "Return only compact JSON with keys: "
    "prompt, building_type, roof_material, roof_color, building_desc, scene_notes. "
    "The prompt must be a single concise lowercase sentence fragment suitable for diffusion training, "
    "begin exactly with 'top-down nadir satellite view of', "
    "describe only the masked primary intact building and its immediate visible context, "
    "focus on reliable visible roof shape, material, color, footprint, and nearby context, "
    "include top-down nadir satellite view, "
    "do not end the prompt with punctuation, "
    "never mention masks, annotations, boxes, or the fact that this is an image, "
    "and avoid hallucinating uncertain details."
)

INSTRUCTION_PRESETS = {
    "damage": DAMAGE_INSTRUCTIONS,
    "intact": INTACT_INSTRUCTIONS,
}

USER_TEXT_PRESETS = {
    "damage": (
        "Describe the primary building only. "
        "Use visible roof/material/color cues when reliable, and describe the post-disaster state accurately. "
        "Set prompt to a compact lowercase fragment that begins exactly with 'top-down nadir satellite view of' and has no ending punctuation. "
        "Return JSON only."
    ),
    "intact": (
        "Describe the masked primary building in its intact pre-disaster state only. "
        "Use visible roof/material/color/shape cues when reliable and keep the wording compact. "
        "Set prompt to a compact lowercase fragment that begins exactly with 'top-down nadir satellite view of' and has no ending punctuation. "
        "Return JSON only."
    ),
}


FIELD_LABELS = {
    "condition_image": "Pre-disaster reference crop",
    "target_image": "Post-disaster target crop",
    "target_composite": "Training target composite crop",
    "mask": "Binary mask of the primary building; white pixels indicate the building of interest",
}


def parse_args():
    p = argparse.ArgumentParser(description="Generate image-specific Stage2 prompts with OpenAI-compatible vision APIs.")
    p.add_argument("--metadata_in", type=str, required=True)
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--errors_output", type=str, default=None)
    p.add_argument("--id_key", type=str, default="crop_id")
    p.add_argument("--image_fields", type=str, default="condition_image,target_image,mask")
    p.add_argument("--model", type=str, default="gpt-4.1-mini")
    p.add_argument("--api_format", type=str, default="responses", choices=["responses", "chat_completions"])
    p.add_argument("--detail", type=str, default="low", choices=["low", "high", "auto"])
    p.add_argument("--api_base", type=str, default="https://api.openai.com/v1")
    p.add_argument("--api_key_env", type=str, default="OPENAI_API_KEY")
    p.add_argument("--instruction_preset", type=str, default="damage", choices=["damage", "intact", "custom"])
    p.add_argument("--instructions_text", type=str, default=None)
    p.add_argument("--instructions_file", type=str, default=None)
    p.add_argument("--prompt_source_label", type=str, default=None)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--trust_env", action="store_true")
    p.add_argument("--max_retries", type=int, default=5)
    p.add_argument("--retry_backoff", type=float, default=2.0)
    p.add_argument("--sleep_sec", type=float, default=0.0)
    p.add_argument("--max_output_tokens", type=int, default=180)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--fail_fast", action="store_true")
    return p.parse_args()


def _mime_for_path(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    return mime or "image/png"


def _image_to_data_url(path: Path) -> str:
    payload = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{_mime_for_path(path)};base64,{payload}"


def _strip_code_fence(text: str) -> str:
    s = text.strip()
    if not s.startswith("```"):
        return s
    lines = s.splitlines()
    if len(lines) >= 2 and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _extract_json_dict(text: str) -> Dict:
    cleaned = _strip_code_fence(text)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        obj = json.loads(cleaned[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("model output is not a valid JSON object")


def _responses_text(obj: Dict) -> str:
    text = obj.get("output_text")
    if text:
        return str(text)

    parts: List[str] = []
    for item in obj.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") == "output_text":
                parts.append(str(content.get("text", "")))
    return "\n".join(x for x in parts if x).strip()


def _chat_completions_text(obj: Dict) -> str:
    choices = obj.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text" and item.get("text"):
                parts.append(str(item.get("text")))
        return "\n".join(parts).strip()
    return ""


def _resolve_instructions(
    instruction_preset: str,
    instructions_text: Optional[str],
    instructions_file: Optional[str],
) -> str:
    if instructions_text and instructions_file:
        raise ValueError("provide only one of instructions_text and instructions_file")
    if instructions_file:
        return Path(instructions_file).read_text(encoding="utf-8").strip()
    if instructions_text:
        return instructions_text.strip()
    if instruction_preset == "custom":
        raise ValueError("instruction_preset=custom requires instructions_text or instructions_file")
    return INSTRUCTION_PRESETS[instruction_preset]


def _build_prompt_request_text(instruction_preset: str) -> str:
    if instruction_preset == "custom":
        return USER_TEXT_PRESETS["intact"]
    return USER_TEXT_PRESETS[instruction_preset]


def _compose_endpoint(api_base: str, endpoint: str) -> str:
    api_base = api_base.rstrip("/")
    if api_base.endswith(endpoint):
        return api_base
    return api_base + endpoint


def _prompt_source_label(args) -> str:
    if args.prompt_source_label:
        return args.prompt_source_label
    host = urlparse(args.api_base).netloc.lower()
    provider = "dashscope" if ("dashscope" in host or "aliyuncs" in host) else "openai_compatible"
    return f"{provider}_{args.api_format}"


def _append_jsonl(path: Path, row: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_existing_ids(path: Path, id_key: str) -> set:
    if not path.exists():
        return set()
    ids = set()
    for row in read_jsonl(str(path)):
        value = row.get(id_key) or row.get("condition_image")
        if value is not None:
            ids.add(str(value))
    return ids


def _build_responses_user_content(
    row: Dict,
    data_root: Path,
    image_fields: Sequence[str],
    detail: str,
    request_text: str,
) -> List[Dict]:
    content: List[Dict] = [
        {
            "type": "input_text",
            "text": request_text,
        }
    ]
    for field in image_fields:
        rel = row.get(field)
        if not rel:
            continue
        path = data_root / rel
        if not path.exists():
            raise FileNotFoundError(f"image field {field} not found: {path}")
        label = FIELD_LABELS.get(field, field)
        content.append({"type": "input_text", "text": f"{label}:"})
        content.append(
            {
                "type": "input_image",
                "image_url": _image_to_data_url(path),
                "detail": detail,
            }
        )
    return content


def _build_chat_user_content(
    row: Dict,
    data_root: Path,
    image_fields: Sequence[str],
    request_text: str,
) -> List[Dict]:
    content: List[Dict] = [{"type": "text", "text": request_text}]
    for field in image_fields:
        rel = row.get(field)
        if not rel:
            continue
        path = data_root / rel
        if not path.exists():
            raise FileNotFoundError(f"image field {field} not found: {path}")
        label = FIELD_LABELS.get(field, field)
        content.append({"type": "text", "text": f"{label}:"})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": _image_to_data_url(path),
                },
            }
        )
    return content


def _request_payload(
    row: Dict,
    data_root: Path,
    image_fields: Sequence[str],
    api_format: str,
    instructions: str,
    instruction_preset: str,
    model: str,
    detail: str,
    max_output_tokens: int,
    temperature: float,
) -> Dict:
    request_text = _build_prompt_request_text(instruction_preset)
    if api_format == "responses":
        return {
            "model": model,
            "instructions": instructions,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "input": [
                {
                    "role": "user",
                    "content": _build_responses_user_content(
                        row,
                        data_root=data_root,
                        image_fields=image_fields,
                        detail=detail,
                        request_text=request_text,
                    ),
                }
            ],
        }
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": instructions},
            {
                "role": "user",
                "content": _build_chat_user_content(
                    row,
                    data_root=data_root,
                    image_fields=image_fields,
                    request_text=request_text,
                ),
            },
        ],
        "temperature": temperature,
        "max_tokens": max_output_tokens,
    }


def _normalize_generation(result: Dict) -> Dict:
    out = {"prompt": str(result.get("prompt", "")).strip()}
    if not out["prompt"]:
        raise ValueError("empty prompt generated")
    for key in [
        "building_type",
        "roof_material",
        "roof_color",
        "damage_desc",
        "building_desc",
        "scene_notes",
    ]:
        value = result.get(key)
        if value is not None:
            out[key] = str(value).strip()
    return out


def _call_responses_api(
    client: httpx.Client,
    api_base: str,
    api_key: str,
    payload: Dict,
    max_retries: int,
    retry_backoff: float,
) -> Tuple[Dict, str]:
    url = _compose_endpoint(api_base, "/responses")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in {429, 500, 502, 503, 504}:
                raise httpx.HTTPStatusError("retryable error", request=resp.request, response=resp)
            resp.raise_for_status()
            obj = resp.json()
            text = _response_text(obj)
            return obj, text
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            time.sleep(retry_backoff ** attempt)
    assert last_exc is not None
    raise last_exc


def _call_chat_completions_api(
    client: httpx.Client,
    api_base: str,
    api_key: str,
    payload: Dict,
    max_retries: int,
    retry_backoff: float,
) -> Tuple[Dict, str]:
    url = _compose_endpoint(api_base, "/chat/completions")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in {429, 500, 502, 503, 504}:
                raise httpx.HTTPStatusError("retryable error", request=resp.request, response=resp)
            resp.raise_for_status()
            obj = resp.json()
            text = _chat_completions_text(obj)
            return obj, text
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            time.sleep(retry_backoff ** attempt)
    assert last_exc is not None
    raise last_exc


def _extract_usage(obj: Dict, api_format: str) -> Tuple[Optional[int], Optional[int]]:
    usage = obj.get("usage") or {}
    if api_format == "responses":
        return usage.get("input_tokens"), usage.get("output_tokens")
    return usage.get("prompt_tokens"), usage.get("completion_tokens")


def _iter_rows(rows: Iterable[Dict], limit: int) -> Iterable[Dict]:
    if limit <= 0:
        yield from rows
        return
    for idx, row in enumerate(rows):
        if idx >= limit:
            break
        yield row


def main():
    args = parse_args()
    api_key = os.getenv(args.api_key_env)
    if not api_key:
        raise SystemExit(f"{args.api_key_env} is not set")

    data_root = Path(args.data_root)
    rows = read_jsonl(args.metadata_in)
    image_fields = [x.strip() for x in args.image_fields.split(",") if x.strip()]
    if not image_fields:
        raise SystemExit("image_fields is empty")
    instructions = _resolve_instructions(
        instruction_preset=args.instruction_preset,
        instructions_text=args.instructions_text,
        instructions_file=args.instructions_file,
    )

    output_path = Path(args.output)
    errors_path = Path(args.errors_output) if args.errors_output else output_path.with_suffix(output_path.suffix + ".errors")

    if args.overwrite:
        if output_path.exists():
            output_path.unlink()
        if errors_path.exists():
            errors_path.unlink()
        done_ids = set()
    else:
        done_ids = _load_existing_ids(output_path, args.id_key)

    client = httpx.Client(timeout=args.timeout, trust_env=args.trust_env)

    processed = 0
    skipped = 0
    failed = 0

    try:
        for row in _iter_rows(rows, args.limit):
            record_id = str(row.get(args.id_key) or row.get("condition_image"))
            if record_id in done_ids:
                skipped += 1
                continue

            payload = _request_payload(
                row=row,
                data_root=data_root,
                image_fields=image_fields,
                api_format=args.api_format,
                instructions=instructions,
                instruction_preset=args.instruction_preset,
                model=args.model,
                detail=args.detail,
                max_output_tokens=args.max_output_tokens,
                temperature=args.temperature,
            )

            try:
                if args.api_format == "responses":
                    obj, text = _call_responses_api(
                        client=client,
                        api_base=args.api_base,
                        api_key=api_key,
                        payload=payload,
                        max_retries=args.max_retries,
                        retry_backoff=args.retry_backoff,
                    )
                else:
                    obj, text = _call_chat_completions_api(
                        client=client,
                        api_base=args.api_base,
                        api_key=api_key,
                        payload=payload,
                        max_retries=args.max_retries,
                        retry_backoff=args.retry_backoff,
                    )
                parsed = _normalize_generation(_extract_json_dict(text))
                out_row = dict(row)
                out_row["prompt"] = parsed["prompt"]
                out_row["prompt_source"] = _prompt_source_label(args)
                out_row["prompt_model"] = args.model
                out_row["prompt_detail"] = args.detail
                out_row["prompt_image_fields"] = image_fields
                out_row["prompt_instruction_preset"] = args.instruction_preset
                out_row["prompt_api_format"] = args.api_format
                out_row["prompt_response_id"] = obj.get("id")
                input_tokens, output_tokens = _extract_usage(obj, args.api_format)
                out_row["prompt_usage_input_tokens"] = input_tokens
                out_row["prompt_usage_output_tokens"] = output_tokens
                for key, value in parsed.items():
                    if key == "prompt":
                        continue
                    out_row[f"api_{key}"] = value
                _append_jsonl(output_path, out_row)
                done_ids.add(record_id)
                processed += 1
                if args.sleep_sec > 0:
                    time.sleep(args.sleep_sec)
                if processed % 10 == 0:
                    print(f"processed={processed} skipped={skipped} failed={failed} last_id={record_id}")
            except Exception as exc:
                failed += 1
                err_row = {
                    "id": record_id,
                    "error": str(exc),
                }
                _append_jsonl(errors_path, err_row)
                print(f"[ERROR] id={record_id} error={exc}")
                if args.fail_fast:
                    raise
    finally:
        client.close()

    print(
        f"prompt generation finished: output={output_path} "
        f"processed={processed} skipped={skipped} failed={failed}"
    )


if __name__ == "__main__":
    main()
