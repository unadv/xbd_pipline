from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_stage2_openai_prompts import (
    _chat_completions_text,
    _compose_endpoint,
    _extract_json_dict,
    _resolve_instructions,
)


def test_extract_json_dict_plain():
    obj = _extract_json_dict('{"prompt":"a building","damage_desc":"minor"}')
    assert obj["prompt"] == "a building"


def test_extract_json_dict_code_fence():
    obj = _extract_json_dict(
        """```json
{"prompt":"a building","damage_desc":"minor"}
```"""
    )
    assert obj["damage_desc"] == "minor"


def test_chat_completions_text_string_content():
    obj = {
        "choices": [
            {
                "message": {
                    "content": '{"prompt":"intact white roof building"}',
                }
            }
        ]
    }
    assert _chat_completions_text(obj) == '{"prompt":"intact white roof building"}'


def test_compose_endpoint_keeps_full_endpoint():
    assert _compose_endpoint("https://api.openai.com/v1/chat/completions", "/chat/completions") == (
        "https://api.openai.com/v1/chat/completions"
    )


def test_resolve_instructions_uses_preset():
    text = _resolve_instructions("intact", None, None)
    assert "intact satellite building inpainting" in text
