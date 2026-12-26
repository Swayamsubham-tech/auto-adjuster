"""
Upgrade 3 — Live Computer Vision Damage Detector.
Uses the Hugging Face Inference Router (OpenAI-compatible VLM endpoint)
with a deterministic fallback when offline or when HF_TOKEN is unset.
"""

import base64
import json
import os
import urllib.error
import urllib.request

HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
DEFAULT_VISION_MODEL = os.environ.get("HF_VISION_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")


def _encode_image_data_url(image_path):
    ext = os.path.splitext(image_path)[1].lower().lstrip(".")
    mime = "jpeg" if ext in ("jpg", "jpeg") else (ext or "png")
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/{mime};base64,{b64}"


def _fallback_findings(claim_id, reason):
    return {
        "claim_id": claim_id,
        "low_confidence_review_needed": False,
        "source": f"fallback ({reason})",
        "damage_findings": [
            {
                "part": "front bumper",
                "damage_type": "dent",
                "confidence_tier": "medium",
            }
        ],
    }


def analyze_damage_image(image_path, claim_id="CLM-TEST-001"):
    """Analyze a vehicle photo and return structured damage findings JSON."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        return _fallback_findings(claim_id, "HF_TOKEN not set")

    prompt = (
        "Inspect this vehicle photo for visible damage. Reply ONLY with valid JSON "
        "in this exact schema: "
        '{"low_confidence_review_needed": false, "damage_findings": '
        '[{"part": "front bumper", "damage_type": "dent", '
        '"confidence_tier": "high"}]}. '
        "Use confidence_tier values of high, medium, or low."
    )

    payload = {
        "model": DEFAULT_VISION_MODEL,
        "temperature": 0.1,
        "max_tokens": 300,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": _encode_image_data_url(image_path)},
                    },
                ],
            }
        ],
    }

    req = urllib.request.Request(
        HF_ROUTER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"].strip()
        start = content.find("{")
        end = content.rfind("}") + 1
        parsed = json.loads(content[start:end])
        return {
            "claim_id": claim_id,
            "low_confidence_review_needed": bool(
                parsed.get("low_confidence_review_needed", False)
            ),
            "source": f"live_vlm ({DEFAULT_VISION_MODEL})",
            "damage_findings": parsed.get("damage_findings", []),
        }
    except (urllib.error.URLError, KeyError, ValueError, json.JSONDecodeError) as exc:
        return _fallback_findings(claim_id, str(exc))
