from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from io import BytesIO
from typing import Any

from PIL import Image, ImageOps


# قاعدة بيانات هندسية مرجعية قياسية (قيم نموذجية + نطاق min/max بوحدات SI)
MATERIALS_DB: dict[str, dict[str, Any]] = {
    "concrete_normal": {
        "name_ar": "خرسانة عادية",
        "name_en": "Normal Concrete",
        "category": "concrete",
        "density_kg_m3": (2300, 2200, 2400),
        "thermal_conductivity_w_mk": (1.70, 1.30, 2.10),
        "specific_heat_j_kgk": (880, 840, 1000),
        "emissivity": (0.90, 0.85, 0.95),
        "notes_ar": "تختلف القيم حسب نسبة الرطوبة والتسليح؛ الخرسانة الخفيفة أقل كثافة وناقلية.",
    },
    "brick_clay_solid": {
        "name_ar": "طوب طيني مصمت (أحمر)",
        "name_en": "Solid Clay Brick",
        "category": "masonry",
        "density_kg_m3": (1800, 1600, 2000),
        "thermal_conductivity_w_mk": (0.72, 0.50, 0.95),
        "specific_heat_j_kgk": (840, 800, 1000),
        "emissivity": (0.93, 0.88, 0.95),
        "notes_ar": "القيم خاصة بالطوب الجاف؛ ارتفاع الرطوبة يرفع الناقلية الحرارية.",
    },
    "brick_clay_hollow": {
        "name_ar": "طوب طيني مفرغ",
        "name_en": "Hollow Clay Brick",
        "category": "masonry",
        "density_kg_m3": (1100, 800, 1400),
        "thermal_conductivity_w_mk": (0.45, 0.30, 0.60),
        "specific_heat_j_kgk": (840, 800, 1000),
        "emissivity": (0.93, 0.88, 0.95),
        "notes_ar": "الكثافة والناقلية مكافئتان للجدار بسبب الفراغات الهوائية داخل الطوبة.",
    },
    "cement_mortar": {
        "name_ar": "ملاط إسمنتي / لياسة",
        "name_en": "Cement Mortar / Plaster",
        "category": "masonry",
        "density_kg_m3": (1800, 1600, 2000),
        "thermal_conductivity_w_mk": (0.93, 0.72, 1.15),
        "specific_heat_j_kgk": (900, 840, 1000),
        "emissivity": (0.91, 0.88, 0.95),
        "notes_ar": "طبقة التشطيب الخارجية قد تخفي خلفها خرسانة أو طوبًا مختلف الخصائص.",
    },
    "gypsum_board": {
        "name_ar": "ألواح جبس (دراي وول)",
        "name_en": "Gypsum Plasterboard",
        "category": "masonry",
        "density_kg_m3": (800, 650, 950),
        "thermal_conductivity_w_mk": (0.21, 0.16, 0.25),
        "specific_heat_j_kgk": (1000, 840, 1090),
        "emissivity": (0.90, 0.85, 0.95),
        "notes_ar": "مادة تشطيب داخلية منخفضة الناقلية نسبيًا مقارنة بالخرسانة.",
    },
    "limestone": {
        "name_ar": "حجر جيري طبيعي",
        "name_en": "Natural Limestone",
        "category": "masonry",
        "density_kg_m3": (2300, 1900, 2600),
        "thermal_conductivity_w_mk": (1.30, 0.80, 2.00),
        "specific_heat_j_kgk": (880, 840, 1000),
        "emissivity": (0.92, 0.88, 0.95),
        "notes_ar": "مسامية الحجر الطبيعي تغيّر الكثافة والناقلية بشكل ملحوظ.",
    },
    "ceramic_tile": {
        "name_ar": "بلاط سيراميك",
        "name_en": "Ceramic Tile",
        "category": "ceramic",
        "density_kg_m3": (2000, 1800, 2300),
        "thermal_conductivity_w_mk": (1.00, 0.80, 1.40),
        "specific_heat_j_kgk": (840, 800, 1000),
        "emissivity": (0.90, 0.85, 0.95),
        "notes_ar": "السطح المزجّج اللامع قد يعطي انعكاسات تؤثر على القراءة الحرارية.",
    },
    "carbon_steel": {
        "name_ar": "فولاذ كربوني",
        "name_en": "Carbon Steel",
        "category": "metal",
        "density_kg_m3": (7850, 7800, 7870),
        "thermal_conductivity_w_mk": (50.0, 43.0, 60.0),
        "specific_heat_j_kgk": (470, 450, 500),
        "emissivity": (0.75, 0.20, 0.90),
        "notes_ar": "الانبعاثية شديدة الحساسية لحالة السطح (المصقول منخفض والصدئ/المطلي مرتفع).",
    },
    "stainless_steel_304": {
        "name_ar": "فولاذ مقاوم للصدأ (304)",
        "name_en": "Stainless Steel 304",
        "category": "metal",
        "density_kg_m3": (7930, 7900, 8000),
        "thermal_conductivity_w_mk": (16.2, 14.0, 17.0),
        "specific_heat_j_kgk": (500, 490, 510),
        "emissivity": (0.25, 0.12, 0.80),
        "notes_ar": "ناقلية أقل بكثير من الفولاذ الكربوني؛ السطح اللامع يسبب انعكاسًا حراريًا عاليًا.",
    },
    "aluminum_6061": {
        "name_ar": "ألمنيوم (سبيكة 6061)",
        "name_en": "Aluminum Alloy 6061",
        "category": "metal",
        "density_kg_m3": (2700, 2660, 2800),
        "thermal_conductivity_w_mk": (167.0, 130.0, 237.0),
        "specific_heat_j_kgk": (896, 880, 910),
        "emissivity": (0.10, 0.04, 0.80),
        "notes_ar": "الألمنيوم النقي تصل ناقليته إلى ~237 W/(m·K)؛ الطلاء أو الأنودة يرفعان الانبعاثية.",
    },
    "copper": {
        "name_ar": "نحاس",
        "name_en": "Copper",
        "category": "metal",
        "density_kg_m3": (8960, 8900, 8960),
        "thermal_conductivity_w_mk": (390.0, 350.0, 401.0),
        "specific_heat_j_kgk": (385, 380, 390),
        "emissivity": (0.15, 0.03, 0.85),
        "notes_ar": "من أعلى المعادن ناقلية حرارية؛ الأكسدة السطحية ترفع الانبعاثية.",
    },
    "wood_pine": {
        "name_ar": "خشب صنوبر (خشب ليّن)",
        "name_en": "Softwood / Pine",
        "category": "wood",
        "density_kg_m3": (500, 400, 650),
        "thermal_conductivity_w_mk": (0.13, 0.10, 0.16),
        "specific_heat_j_kgk": (1600, 1380, 2100),
        "emissivity": (0.90, 0.82, 0.95),
        "notes_ar": "القيم عمودية على الألياف؛ ترتفع الكثافة والسعة الحرارية مع زيادة الرطوبة.",
    },
    "wood_oak": {
        "name_ar": "خشب بلوط (خشب صلب)",
        "name_en": "Hardwood / Oak",
        "category": "wood",
        "density_kg_m3": (700, 600, 850),
        "thermal_conductivity_w_mk": (0.17, 0.14, 0.21),
        "specific_heat_j_kgk": (1600, 1300, 2000),
        "emissivity": (0.90, 0.82, 0.95),
        "notes_ar": "الخشب الصلب أعلى كثافة وناقلية قليلًا من الخشب الليّن.",
    },
    "glass_soda_lime": {
        "name_ar": "زجاج نوافذ عادي",
        "name_en": "Soda-Lime Glass",
        "category": "glass",
        "density_kg_m3": (2500, 2450, 2550),
        "thermal_conductivity_w_mk": (1.00, 0.80, 1.10),
        "specific_heat_j_kgk": (750, 720, 840),
        "emissivity": (0.92, 0.85, 0.95),
        "notes_ar": "الزجاج يعكس الأشعة تحت الحمراء بشدة عند الزوايا المائلة.",
    },
    "eps_foam": {
        "name_ar": "بوليسترين ممدد عازل (EPS)",
        "name_en": "Expanded Polystyrene (EPS)",
        "category": "insulation",
        "density_kg_m3": (20, 15, 35),
        "thermal_conductivity_w_mk": (0.036, 0.031, 0.042),
        "specific_heat_j_kgk": (1450, 1300, 1500),
        "emissivity": (0.80, 0.60, 0.90),
        "notes_ar": "مادة عزل حراري منخفضة الكثافة والناقلية جدًا.",
    },
    "mineral_wool": {
        "name_ar": "صوف صخري / معدني عازل",
        "name_en": "Mineral / Rock Wool",
        "category": "insulation",
        "density_kg_m3": (60, 30, 150),
        "thermal_conductivity_w_mk": (0.038, 0.033, 0.045),
        "specific_heat_j_kgk": (1030, 840, 1050),
        "emissivity": (0.90, 0.85, 0.95),
        "notes_ar": "الأداء العازل يتراجع بشدة إذا تشبّعت الألياف بالرطوبة.",
    },
    "pvc_rigid": {
        "name_ar": "بلاستيك PVC صلب",
        "name_en": "Rigid PVC",
        "category": "polymer",
        "density_kg_m3": (1390, 1300, 1450),
        "thermal_conductivity_w_mk": (0.17, 0.14, 0.21),
        "specific_heat_j_kgk": (1000, 900, 1100),
        "emissivity": (0.92, 0.88, 0.96),
        "notes_ar": "البوليمرات الأخرى (مثل PE أو PP أو ABS) لها كثافة وناقلية مختلفة.",
    },
}

ALLOWED_IDS_TEXT = ", ".join(list(MATERIALS_DB.keys()) + ["unknown"])

SYSTEM_PROMPT = (
    "You are an engineering material visual classifier. "
    "Classify the primary visible material in the image into ONE exact material_id "
    f"from this list: [{ALLOWED_IDS_TEXT}]. "
    "Return ONLY valid JSON matching this exact schema:\n"
    "{\n"
    '  "material_id": "string from allowed list",\n'
    '  "alternatives": ["up to 2 other possible material_id values"],\n'
    '  "confidence": 0.0,\n'
    '  "surface_condition_ar": "وصف قصير لحالة السطح",\n'
    '  "visible_defects_ar": ["عيوب مرئية إن وجدت"],\n'
    '  "visual_reasoning_ar": "سبب اختيار هذه المادة باختصار"\n'
    "}"
)


def is_material_ai_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def list_material_catalog() -> list[dict[str, str]]:
    return [
        {
            "material_id": mid,
            "name_ar": entry["name_ar"],
            "name_en": entry["name_en"],
            "category": entry["category"],
        }
        for mid, entry in MATERIALS_DB.items()
    ]


def _make_metric(
    label_ar: str,
    symbol: str,
    typical: float,
    vmin: float,
    vmax: float,
    unit: str,
    unit_ar: str,
    decimals: int = 2,
) -> dict[str, Any]:
    fmt = f"{{:,.{decimals}f}}" if decimals > 0 else "{:,.0f}"
    return {
        "label_ar": label_ar,
        "symbol": symbol,
        "typical": typical,
        "min": vmin,
        "max": vmax,
        "unit": unit,
        "unit_ar": unit_ar,
        "display": f"{fmt.format(typical)} {unit} ({fmt.format(vmin)}–{fmt.format(vmax)})",
    }


def _build_response(
    material_id: str,
    confidence: float,
    surface_condition_ar: str,
    visible_defects_ar: list[str],
    visual_reasoning_ar: str,
    alternatives: list[str],
    data_source: str,
    model_used: str,
    volume_m3: float | None = None,
    mass_kg: float | None = None,
) -> dict[str, Any]:
    mid = material_id.strip().lower()
    valid_alts = [
        {
            "material_id": a,
            "name_ar": MATERIALS_DB[a]["name_ar"],
            "name_en": MATERIALS_DB[a]["name_en"],
        }
        for a in alternatives
        if isinstance(a, str) and a.strip().lower() in MATERIALS_DB and a.strip().lower() != mid
    ][:2]

    if mid not in MATERIALS_DB:
        return {
            "status": "unknown_material",
            "material_id": "unknown",
            "material_name_ar": "مادة غير محددة بثقة",
            "material_name_en": "Unidentified Material",
            "confidence": confidence,
            "properties": None,
            "alternatives": valid_alts,
            "surface_condition_ar": surface_condition_ar,
            "visible_defects_ar": visible_defects_ar,
            "visual_reasoning_ar": visual_reasoning_ar,
            "model_used": model_used,
            "data_source": data_source,
            "measurement_disclaimer_ar": (
                "تعذّر مطابقة الصورة بمادة مؤكدة في قاعدة البيانات المرجعية. "
                "يرجى إضافة وصف توضيحي أو اختيار المادة يدويًا."
            ),
        }

    entry = MATERIALS_DB[mid]
    d_typ, d_min, d_max = entry["density_kg_m3"]
    k_typ, k_min, k_max = entry["thermal_conductivity_w_mk"]
    cp_typ, cp_min, cp_max = entry["specific_heat_j_kgk"]
    e_typ, e_min, e_max = entry["emissivity"]

    vhc_typ = round(d_typ * cp_typ)
    vhc_min = round(d_min * cp_min)
    vhc_max = round(d_max * cp_max)

    density_metric = _make_metric("الكثافة", "ρ", d_typ, d_min, d_max, "kg/m³", "كجم/م³", decimals=0)
    k_metric = _make_metric(
        "الناقلية الحرارية", "k", k_typ, k_min, k_max, "W/(m·K)", "واط/(م·كلفن)", decimals=3 if k_typ < 0.1 else 2
    )
    cp_metric = _make_metric(
        "السعة الحرارية النوعية", "cₚ", cp_typ, cp_min, cp_max, "J/(kg·K)", "جول/(كجم·كلفن)", decimals=0
    )
    vhc_metric = _make_metric(
        "السعة الحرارية الحجمية", "ρ·cₚ", vhc_typ, vhc_min, vhc_max, "J/(m³·K)", "جول/(م³·كلفن)", decimals=0
    )
    em_metric = _make_metric("الانبعاثية الحرارية", "ε", e_typ, e_min, e_max, "dimensionless", "دون وحدة", decimals=2)

    density_source = "reference_database"
    measured_density = None
    estimated_mass_kg = None
    total_heat_capacity = None

    has_vol = volume_m3 is not None and volume_m3 > 0
    has_mass = mass_kg is not None and mass_kg > 0

    if has_vol and has_mass:
        measured_density = round(mass_kg / volume_m3, 2)
        density_source = "calculated_from_mass_and_volume"
        density_metric["typical"] = measured_density
        density_metric["display"] = f"{measured_density:,.2f} kg/m³ (من m/V)"
        estimated_mass_kg = round(mass_kg, 3)
        total_c_val = round(mass_kg * cp_typ, 1)
        total_heat_capacity = {
            "label_ar": "السعة الحرارية الكلية للجسم",
            "symbol": "C",
            "value": total_c_val,
            "unit": "J/K",
            "unit_ar": "جول/كلفن",
            "display": f"{total_c_val:,.1f} J/K",
        }
    elif has_vol:
        estimated_mass_kg = round(d_typ * volume_m3, 3)
        total_c_val = round(estimated_mass_kg * cp_typ, 1)
        total_heat_capacity = {
            "label_ar": "السعة الحرارية الكلية التقديرية",
            "symbol": "C",
            "value": total_c_val,
            "unit": "J/K",
            "unit_ar": "جول/كلفن",
            "display": f"{total_c_val:,.1f} J/K",
        }
    elif has_mass:
        estimated_mass_kg = round(mass_kg, 3)
        total_c_val = round(mass_kg * cp_typ, 1)
        total_heat_capacity = {
            "label_ar": "السعة الحرارية الكلية التقديرية",
            "symbol": "C",
            "value": total_c_val,
            "unit": "J/K",
            "unit_ar": "جول/كلفن",
            "display": f"{total_c_val:,.1f} J/K",
        }

    return {
        "status": "ok",
        "material_id": mid,
        "material_name_ar": entry["name_ar"],
        "material_name_en": entry["name_en"],
        "category": entry["category"],
        "confidence": round(max(0.0, min(1.0, float(confidence))), 2),
        "properties": {
            "density": density_metric,
            "thermal_conductivity": k_metric,
            "specific_heat_capacity": cp_metric,
            "volumetric_heat_capacity": vhc_metric,
            "emissivity": em_metric,
            "total_heat_capacity": total_heat_capacity,
        },
        "object_calculations": {
            "volume_m3": volume_m3 if has_vol else None,
            "mass_kg": estimated_mass_kg,
            "measured_density_kg_m3": measured_density,
            "density_source": density_source,
        },
        "density_kg_m3": {"typical": measured_density or d_typ, "min": d_min, "max": d_max, "unit": "kg/m³"},
        "thermal_conductivity_w_mk": {"typical": k_typ, "min": k_min, "max": k_max, "unit": "W/(m·K)"},
        "specific_heat_j_kgk": {"typical": cp_typ, "min": cp_min, "max": cp_max, "unit": "J/(kg·K)"},
        "emissivity": {"typical": e_typ, "min": e_min, "max": e_max, "unit": "dimensionless"},
        "alternatives": valid_alts,
        "surface_condition_ar": surface_condition_ar,
        "visible_defects_ar": visible_defects_ar,
        "engineering_notes_ar": entry["notes_ar"],
        "visual_reasoning_ar": visual_reasoning_ar,
        "model_used": model_used,
        "data_source": data_source,
        "measurement_disclaimer_ar": (
            "القيم مستخرجة من قاعدة بيانات هندسية مرجعية (ISO 10456 / ASHRAE) بناءً على تصنيف المادة "
            "بصريًا، وليست قياسًا مخبريًا مباشرًا."
        ),
    }


def _prepare_image_base64(image_bytes: bytes, max_dim: int = 1024) -> str:
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((max_dim, max_dim))
            buffer = BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            return base64.b64encode(buffer.getvalue()).decode("utf-8")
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


def analyze_material_sync(
    image_bytes: bytes | None = None,
    user_hint: str = "",
    material_override: str = "",
    volume_m3: float | None = None,
    mass_kg: float | None = None,
) -> dict[str, Any]:
    override_id = material_override.strip().lower()
    if override_id:
        if override_id not in MATERIALS_DB:
            raise ValueError(f"معرّف المادة غير موجود في قاعدة البيانات: {override_id}")
        return _build_response(
            material_id=override_id,
            confidence=1.0,
            surface_condition_ar="محددة يدويًا من المستخدم",
            visible_defects_ar=[],
            visual_reasoning_ar="تم اختيار المادة مباشرة من قائمة المواد المرجعية.",
            alternatives=[],
            data_source="user_selected_reference_db",
            model_used="manual_override",
            volume_m3=volume_m3,
            mass_kg=mass_kg,
        )

    if not image_bytes:
        raise ValueError("يجب إرفاق صورة أو اختيار material_override.")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

    if not api_key:
        raise RuntimeError("متغيّر GEMINI_API_KEY غير مضبوط على الخادم.")

    image_b64 = _prepare_image_base64(image_bytes)

    prompt_text = "Classify the primary visible material in this image."
    if user_hint.strip():
        prompt_text += f" User context: {user_hint.strip()}"

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt_text},
                    {"inlineData": {"mimeType": "image/jpeg", "data": image_b64}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 2048,
            "responseMimeType": "application/json",
        },
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini API error ({exc.code}): {err_body[:400]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"تعذّر الاتصال بخادم Gemini API: {exc.reason}") from exc

    try:
        parts = body["candidates"][0]["content"]["parts"]
        content = "\n".join(
            part.get("text", "")
            for part in parts
            if isinstance(part, dict) and not part.get("thought")
        )
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"صيغة استجابة غير متوقعة من Gemini API: {str(body)[:300]}") from exc

    parsed = _extract_json_object(content)
    material_id = str(parsed.get("material_id", "unknown"))
    alternatives = parsed.get("alternatives", [])
    if not isinstance(alternatives, list):
        alternatives = []
    defects = parsed.get("visible_defects_ar", [])
    if not isinstance(defects, list):
        defects = []

    try:
        confidence = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    return _build_response(
        material_id=material_id,
        confidence=confidence,
        surface_condition_ar=str(parsed.get("surface_condition_ar", "")),
        visible_defects_ar=[str(d) for d in defects],
        visual_reasoning_ar=str(parsed.get("visual_reasoning_ar", "")),
        alternatives=[str(a) for a in alternatives],
        data_source="ai_classified_reference_db",
        model_used=model,
        volume_m3=volume_m3,
        mass_kg=mass_kg,
    )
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

    parsed = _extract_json_object(str(content))
    material_id = str(parsed.get("material_id", "unknown"))
    alternatives = parsed.get("alternatives", [])
    if not isinstance(alternatives, list):
        alternatives = []
    defects = parsed.get("visible_defects_ar", [])
    if not isinstance(defects, list):
        defects = []

    try:
        confidence = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    return _build_response(
        material_id=material_id,
        confidence=confidence,
        surface_condition_ar=str(parsed.get("surface_condition_ar", "")),
        visible_defects_ar=[str(d) for d in defects],
        visual_reasoning_ar=str(parsed.get("visual_reasoning_ar", "")),
        alternatives=[str(a) for a in alternatives],
        data_source="ai_classified_reference_db",
        model_used=model,
        volume_m3=volume_m3,
        mass_kg=mass_kg,
    )
