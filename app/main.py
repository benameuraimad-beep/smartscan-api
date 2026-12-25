import asyncio
import os
from typing import Optional
from fastapi import File, Form, HTTPException, UploadFile
from app.services.material_ai import (
    analyze_material_sync,
    is_material_ai_configured,
    list_material_catalog,
)


def _parse_optional_float(raw: str, field_name: str) -> Optional[float]:
    val = (raw or "").strip()
    if not val:
        return None
    try:
        num = float(val)
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail=f"قيمة {field_name} يجب أن تكون رقمًا."
        ) from exc
    if num <= 0:
        raise HTTPException(
            status_code=400, detail=f"قيمة {field_name} يجب أن تكون أكبر من الصفر."
        )
    return num


@app.get("/api/v1/material/catalog")
async def material_catalog_endpoint():
    return {"materials": list_material_catalog()}


@app.post("/api/v1/material/analyze")
async def analyze_material_endpoint(
    file: Optional[UploadFile] = File(default=None),
    hint: str = Form(default=""),
    material_override: str = Form(default=""),
    volume_m3: str = Form(default=""),
    mass_kg: str = Form(default=""),
):
    vol = _parse_optional_float(volume_m3, "volume_m3")
    mass = _parse_optional_float(mass_kg, "mass_kg")

    if not material_override.strip():
        if not is_material_ai_configured():
            raise HTTPException(
                status_code=503,
                detail="Material AI is not configured (missing NVIDIA_API_KEY or NVIDIA_MODEL).",
            )
        if file is None:
            raise HTTPException(
                status_code=400,
                detail="يرجى رفع صورة أو اختيار مادة يدويًا عبر material_override.",
            )

    image_bytes = None
    if file is not None:
        image_bytes = await file.read()
        max_bytes = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
        if len(image_bytes) > max_bytes:
            raise HTTPException(status_code=413, detail="حجم الصورة يتجاوز الحد المسموح به.")

    try:
        return await asyncio.to_thread(
            analyze_material_sync,
            image_bytes,
            hint,
            material_override,
            vol,
            mass,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
