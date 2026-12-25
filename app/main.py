from __future__ import annotations


from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.config import settings
from app.schemas import (
    CapabilitiesInfo,
    FastApiHealthResponse,
    ReconstructionJobCreated,
    ReconstructionJobState,
    ThermalAnalysisResponse,
    ThermalCalibrationApplied,
)
from app.security import verify_api_auth
from app.services.reconstruction_engine import reconstruction_manager
from app.services.thermal_engine import analyze_thermal_file

app = FastAPI(title="SmartScan 3D Backend API", version=settings.app_version)

# إعداد CORS لدعم الترويسات المخصّصة (Authorization و X-API-Key)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "X-API-Key", "Content-Type", "Accept"],
)


# --- معالجات الأخطاء الموحّدة حسب العقد البرمجي { error: { code, message, details? } } ---
@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict) and "code" in exc.detail and "message" in exc.detail:
        payload = {"error": exc.detail}
    else:
        payload = {"error": {"code": f"HTTP_{exc.status_code}", "message": str(exc.detail)}}
    return JSONResponse(status_code=exc.status_code, content=payload)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "Invalid request parameters.",
                "details": exc.errors(),
            }
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": {"code": "INTERNAL_SERVER_ERROR", "message": str(exc)}},
    )


def _detect_gpu() -> tuple[bool, str | None]:
    if settings.gpu_name_override:
        return True, settings.gpu_name_override
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return True, str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return False, None


# 1) فحص الصحة والقدرات
@app.get("/api/v1/health", response_model=FastApiHealthResponse, dependencies=[Depends(verify_api_auth)])
async def health_check() -> FastApiHealthResponse:
    gpu_ok, gpu_name = _detect_gpu()
    return FastApiHealthResponse(
        status="ok",
        version=settings.app_version,
        capabilities=CapabilitiesInfo(
            reconstruction_3d=True,
            radiometric_thermal=True,
            material_ai=False,
            gpu_available=gpu_ok,
            gpu_name=gpu_name,
        ),
        max_upload_mb=settings.max_upload_mb,
    )


# 2) إنشاء مهمة إعادة بناء ثلاثي الأبعاد (يدعم files و files[] تلقائيًا)
@app.post(
    "/api/v1/reconstruct",
    response_model=ReconstructionJobCreated,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_api_auth)],
)
async def create_reconstruction_job(request: Request) -> ReconstructionJobCreated:
    form = await request.form()
    project_id = str(form.get("project_id") or "").strip()

    scan_id = str(form.get("scan_id") or "").strip()
    quality_raw = str(form.get("quality") or "standard").strip().lower()

    if not project_id or not scan_id:
        raise HTTPException(
            status_code=400,
            detail={"code": "MISSING_IDS", "message": "project_id and scan_id are required."},
        )

    quality: Literal["draft", "standard", "high"] = (
        quality_raw if quality_raw in {"draft", "standard", "high"} else "standard"  # type: ignore
    )

    target_scale_m: float | None = None
    raw_scale = form.get("target_scale_m")
    if raw_scale not in (None, ""):
        try:
            target_scale_m = float(str(raw_scale))
            if target_scale_m <= 0:
                raise ValueError
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail={"code": "INVALID_SCALE", "message": "target_scale_m must be a positive number in meters."},
            )

    # قراءة الملفات سواء أُرسلت تحت مفتاح "files" أو "files[]"
    raw_uploads = [
        item
        for key, item in form.multi_items()
        if key in {"files", "files[]"} and hasattr(item, "read")
    ]
    if not raw_uploads:
        raise HTTPException(
            status_code=400,
            detail={"code": "NO_FILES", "message": "At least one image/video file must be uploaded."},
        )

    uploaded_files: list[tuple[str, bytes]] = []
    total_bytes = 0
    for up in raw_uploads:
        content = await up.read()  # type: ignore
        total_bytes += len(content)
        if total_bytes > settings.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail={
                    "code": "PAYLOAD_TOO_LARGE",
                    "message": f"Total upload exceeds {settings.max_upload_mb} MB limit.",
                },
            )
        uploaded_files.append((getattr(up, "filename", "upload.bin"), content))

    return reconstruction_manager.create_job(
        project_id=project_id,
        scan_id=scan_id,
        quality=quality,
        target_scale_m=target_scale_m,
        uploaded_files=uploaded_files,
    )


# 3) الاستعلام عن حالة المهمة
@app.get(
    "/api/v1/jobs/{job_id}",
    response_model=ReconstructionJobState,
    dependencies=[Depends(verify_api_auth)],
)
async def get_reconstruction_job(job_id: str) -> ReconstructionJobState:
    job = reconstruction_manager.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=404,
            detail={"code": "JOB_NOT_FOUND", "message": f"Job {job_id} was not found."},
        )
    return job


# 4) إلغاء المهمة
@app.delete(
    "/api/v1/jobs/{job_id}",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_auth)],
)
async def cancel_reconstruction_job(job_id: str) -> dict:
    ok = reconstruction_manager.cancel_job(job_id)
    if not ok:
        raise HTTPException(
            status_code=404,
            detail={"code": "JOB_NOT_FOUND", "message": f"Job {job_id} was not found."},
        )
    return {"job_id": job_id, "status": "cancelled"}


# 5) تنزيل ملفات GLB / المعاينة الناتجة عن إعادة البناء
@app.get("/api/v1/artifacts/{job_id}/{filename}", dependencies=[Depends(verify_api_auth)])
async def download_reconstruction_artifact(job_id: str, filename: str) -> FileResponse:
    safe_name = Path(filename).name
    if safe_name not in {"model.glb", "preview.png"}:
        raise HTTPException(status_code=404, detail={"code": "ARTIFACT_NOT_FOUND", "message": "Unknown artifact."})

    file_path = settings.storage_dir / "jobs" / Path(job_id).name / safe_name
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail={"code": "ARTIFACT_NOT_FOUND", "message": "Artifact not ready."})


    media_type = "model/gltf-binary" if safe_name.endswith(".glb") else "image/png"
    return FileResponse(path=file_path, media_type=media_type, filename=safe_name)


# 6) التحليل الحراري الإشعاعي
@app.post(
    "/api/v1/thermal/analyze",
    response_model=ThermalAnalysisResponse,
    dependencies=[Depends(verify_api_auth)],
)
async def thermal_analyze(
    file: UploadFile = File(...),
    emissivity: float = Form(0.95, ge=0.05, le=1.0),
    ambient_temp_c: float = Form(22.0),
    reflected_temp_c: float = Form(22.0),
    distance_m: float = Form(2.0, gt=0.0),
    relative_humidity_pct: float = Form(50.0, ge=0.0, le=100.0),
) -> ThermalAnalysisResponse:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail={"code": "EMPTY_FILE", "message": "Uploaded thermal file is empty."})
    if len(raw) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail={"code": "PAYLOAD_TOO_LARGE", "message": f"File exceeds {settings.max_upload_mb} MB limit."},
        )

    calibration = ThermalCalibrationApplied(
        emissivity=emissivity,
        ambient_temp_c=ambient_temp_c,
        reflected_temp_c=reflected_temp_c,
        distance_m=distance_m,
        relative_humidity_pct=relative_humidity_pct,
    )
    return analyze_thermal_file(raw_bytes=raw, filename=file.filename or "thermal.tif", calibration=calibration)


# 7) تنزيل خريطة الحرارة PNG
@app.get("/api/v1/thermal/artifacts/{analysis_id}/{filename}", dependencies=[Depends(verify_api_auth)])
async def download_thermal_artifact(analysis_id: str, filename: str) -> FileResponse:
    safe_name = Path(filename).name
    if safe_name != "heatmap.png":
        raise HTTPException(status_code=404, detail={"code": "ARTIFACT_NOT_FOUND", "message": "Unknown thermal artifact."})

    file_path = settings.storage_dir / "thermal" / Path(analysis_id).name / safe_name
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail={"code": "ARTIFACT_NOT_FOUND", "message": "Heatmap not found."})

    return FileResponse(path=file_path, media_type="image/png", filename=safe_name)

import asyncio
import os
from fastapi import File, Form, HTTPException, UploadFile
from app.services.material_ai import analyze_material_sync, is_material_ai_configured


@app.post("/api/v1/material/analyze")
async def analyze_material_endpoint(
    file: UploadFile = File(...),
    hint: str = Form(default=""),
):
    if not is_material_ai_configured():
        raise HTTPException(
            status_code=503,
            detail="Material AI is not configured (missing NVIDIA_API_KEY or NVIDIA_MODEL).",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="ملف الصورة المرفوع فارغ.")

    max_bytes = int(os.getenv("MAX_UPLOAD_MB", "100")) * 1024 * 1024
    if len(image_bytes) > max_bytes:
        raise HTTPException(status_code=413, detail="حجم الصورة يتجاوز الحد المسموح به.")

    try:
        return await asyncio.to_thread(analyze_material_sync, image_bytes, hint)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc