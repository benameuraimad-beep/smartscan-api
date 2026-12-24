from __future__ import annotations
from app.services.material_ai import analyze_material_sync, is_material_ai_configured
import base64
import json
import os
import urllib.error
import urllib.request
from io import BytesIO
from typing import Any

from PIL import Image, ImageOps


SYSTEM_PROMPT = (
    "You are an engineering materials identification assistant. "
    "Examine the uploaded image and identify the primary visible material. "
    "Return ONLY valid JSON matching the exact schema below, with no extra text. "
    "Important: Values for density, thermal conductivity, specific heat, and emissivity "
    "MUST be standard textbook engineering reference ranges for the identified material class "
    "(not claims of direct physical measurement). If the material cannot be determined, "
    "set confidence low and return null for uncertain numeric fields.\n\n"
    "Required JSON schema:\n"
    "{\n"
    '  "material_name_en": "string",\n'
    '  "material_name_ar": "string",\n'
    '  "category": "metal | masonry | concrete | wood | polymer | glass | insulation | ceramic | composite | other",\n'
    '  "confidence": 0.0,\n'
    '  "density_kg_m3": {"typical": 0, "min": 0, "max": 0},\n'
    '  "thermal_conductivity_w_mk": {"typical": 0.0, "min": 0.0, "max": 0.0},\n'
    '  "specific_heat_j_kgk": {"typical": 0, "min": 0, "max": 0},\n'
    '  "emissivity": {"typical": 0.0, "min": 0.0, "max": 0.0},\n'
    '  "surface_condition": "string",\n'
    '  "visible_defects_ar": ["string"],\n'
    '  "engineering_notes_ar": "string"\n'
    "}"
)


def is_material_ai_configured() -> bool:
    return bool(
        os.getenv("NVIDIA_API_KEY", "").strip()
        and os.getenv("NVIDIA_MODEL", "").strip()
    )


def _prepare_image_data_url(image_bytes: bytes, max_dim: int = 1024) -> str:
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((max_dim, max_dim))
            buffer = BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception as exc:
        raise ValueError(f"تعذّر قراءة الصورة المرفوعة: {exc}") from exc


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("لم يُرجِع النموذج استجابة JSON صالحة.")


def analyze_material_sync(image_bytes: bytes, user_hint: str = "") -> dict[str, Any]:
    api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    model = os.getenv("NVIDIA_MODEL", "").strip()
    api_url = os.getenv(
        "NVIDIA_API_URL",
        "https://integrate.api.nvidia.com/v1/chat/completions",
    ).strip()

    if not api_key or not model:
        raise RuntimeError("متغيّرات NVIDIA_API_KEY أو NVIDIA_MODEL غير مضبوطة على الخادم.")

    data_url = _prepare_image_data_url(image_bytes)

    prompt_text = (
        "Identify the main material in this image and provide its standard "
        "engineering reference properties."
    )
    if user_hint.strip():
        prompt_text += f" Additional user context: {user_hint.strip()}"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
        "temperature": 0.1,
        "max_tokens": 900,
    }

    req = urllib.request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "SmartScan3D/1.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"NVIDIA NIM API error ({exc.code}): {err_body[:400]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"تعذّر الاتصال بخادم NVIDIA NIM: {exc.reason}") from exc

    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"صيغة استجابة غير متوقعة من NVIDIA NIM: {str(body)[:300]}") from exc

    if isinstance(content, list):
        content = "\n".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )

    result = _extract_json_object(str(content))
    result["model_used"] = model
    result["data_source"] = "ai_estimated_reference"
    result["measurement_disclaimer_ar"] = (
        "هذه القيم نطاقات هندسية مرجعية تقديرية مبنية على تصنيف المادة بصريًا، "
        "وليست قياسات مخبرية أو فيزيائية مباشرة."
    )
    return result
