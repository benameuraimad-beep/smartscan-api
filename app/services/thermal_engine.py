from __future__ import annotations

import io
import uuid
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy.ndimage import maximum_filter

from app.config import settings
from app.schemas import (
    DownsampledTemperatureGrid,
    ThermalAnalysisResponse,
    ThermalCalibrationApplied,
    ThermalHistogramBin,
    ThermalHotspot,
    ThermalStats,
)

# جدول ألوان Ironbow حراري خفيف (لا يتطلب matplotlib)
_IRONBOW_STOPS = np.array(
    [
        [0, 0, 10],
        [45, 11, 90],
        [120, 28, 109],
        [187, 55, 84],
        [237, 105, 37],
        [252, 181, 25],
        [252, 255, 164],
    ],
    dtype=np.float32,
)


def _apply_ironbow_colormap(temp_c: np.ndarray) -> Image.Image:
    t_min = float(np.nanmin(temp_c))
    t_max = float(np.nanmax(temp_c))
    span = max(t_max - t_min, 1e-6)
    norm = np.clip((temp_c - t_min) / span, 0.0, 1.0)

    scaled = norm * (len(_IRONBOW_STOPS) - 1)
    idx_low = np.floor(scaled).astype(np.int32)
    idx_high = np.minimum(idx_low + 1, len(_IRONBOW_STOPS) - 1)
    frac = (scaled - idx_low)[..., None]

    rgb = _IRONBOW_STOPS[idx_low] * (1.0 - frac) + _IRONBOW_STOPS[idx_high] * frac
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def _apply_radiometric_correction(
    apparent_c: np.ndarray,
    emissivity: float,
    reflected_temp_c: float,
) -> np.ndarray:
    """
    تصحيح إشعاعي مبسط بناءً على قانون ستيفان-بولتزمان:
    T_obj = ((T_app^4 - (1 - eps) * T_refl^4) / eps) ^ (1/4)
    """
    t_app_k = np.maximum(apparent_c + 273.15, 1.0)
    t_refl_k = max(reflected_temp_c + 273.15, 1.0)

    radiance_obj = (t_app_k**4 - (1.0 - emissivity) * (t_refl_k**4)) / emissivity
    # حماية من الجذر الرابع لقيم سالبة عند انبعاثية منخفضة جدًا مثل الألمنيوم المصقول
    radiance_obj = np.maximum(radiance_obj, 1.0)
    return (radiance_obj**0.25) - 273.15


def _try_extract_flir_rjpeg(file_path: Path) -> tuple[np.ndarray, str | None] | None:
    try:
        import flirimageextractor  # type: ignore

        flir = flirimageextractor.FlirImageExtractor()
        flir.process_image(str(file_path))
        thermal_np = flir.get_thermal_np()
        if thermal_np is not None and thermal_np.size > 0:
            return thermal_np.astype(np.float32), "FLIR Radiometric JPEG"
    except Exception:
        return None
    return None


def _try_extract_radiometric_tiff(raw_bytes: bytes) -> tuple[np.ndarray, str | None, list[str]] | None:
    warnings: list[str] = []
    try:
        with tifffile.TiffFile(io.BytesIO(raw_bytes)) as tif:
            arr = tif.asarray()
            tags = tif.pages[0].tags
            model = str(tags["Model"].value).strip() if "Model" in tags else "16-bit Radiometric TIFF"

        if arr.ndim == 3:
            arr = arr[..., 0]

        if arr.dtype == np.float32 or arr.dtype == np.float64:
            # يُفترض أنها درجات مئوية مباشرة إذا كانت ضمن نطاق منطقي (-100 إلى 1500)
            arr_f = arr.astype(np.float32)
            if float(np.nanmax(arr_f)) > 200.0 and float(np.nanmin(arr_f)) > 150.0:
                arr_f = arr_f - 273.15
                warnings.append("Float TIFF values detected in Kelvin; converted to Celsius.")
            return arr_f, model, warnings

        if arr.dtype == np.uint16:
            arr_f = arr.astype(np.float32)
            median_val = float(np.median(arr_f))
            # الكشف التلقائي عن عامل المقياس الشائع في كاميرات FLIR Tau / Boson / Seek (0.04 K أو 0.01 K)
            if 20000.0 <= median_val <= 45000.0:
                temp_c = (arr_f * 0.01) - 273.15
                warnings.append("Applied standard 0.01 K/count linear radiometric TIFF scaling.")
            else:
                temp_c = (arr_f * 0.04) - 273.15
                warnings.append("Applied standard 0.04 K/count linear radiometric TIFF scaling.")
            return temp_c, model, warnings
    except Exception:
        return None
    return None


def _build_12_bin_histogram(values: np.ndarray) -> list[ThermalHistogramBin]:
    flat = values[np.isfinite(values)]
    total = max(int(flat.size), 1)
    v_min = float(np.min(flat))
    v_max = float(np.max(flat))
    if abs(v_max - v_min) < 1e-6:
        v_max = v_min + 1.0

    counts, edges = np.histogram(flat, bins=12, range=(v_min, v_max))
    bins: list[ThermalHistogramBin] = []
    for i in range(12):
        c = int(counts[i])
        bins.append(
            ThermalHistogramBin(
                bin_index=i,
                range_min_c=round(float(edges[i]), 2),
                range_max_c=round(float(edges[i + 1]), 2),
                count=c,
                ratio=round(c / total, 4),
            )
        )
    return bins


def _detect_hotspots(temp_c: np.ndarray, max_points: int = 3) -> list[ThermalHotspot]:
    h, w = temp_c.shape
    neighborhood = max(min(h, w) // 12, 5)
    local_max = maximum_filter(temp_c, size=neighborhood) == temp_c
    ys, xs = np.where(local_max)
    if len(ys) == 0:
        return []

    vals = temp_c[ys, xs]
    order = np.argsort(vals)[::-1]

    selected: list[ThermalHotspot] = []
    min_dist_norm_sq = 0.08**2
    for idx in order:
        x_norm = float(xs[idx]) / max(w - 1, 1)
        y_norm = float(ys[idx]) / max(h - 1, 1)
        if any((x_norm - p.x_norm) ** 2 + (y_norm - p.y_norm) ** 2 < min_dist_norm_sq for p in selected):
            continue
        selected.append(
            ThermalHotspot(
                x_norm=round(x_norm, 4),
                y_norm=round(y_norm, 4),
                temp_c=round(float(vals[idx]), 2),
                label=f"Hotspot #{len(selected) + 1}",
            )
        )
        if len(selected) >= max_points:
            break
    return selected


def _downsample_grid(temp_c: np.ndarray, target_w: int = 64, target_h: int = 48) -> DownsampledTemperatureGrid:
    img_f = Image.fromarray(temp_c.astype(np.float32), mode="F")
    resized = img_f.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    return DownsampledTemperatureGrid(
        width=target_w,
        height=target_h,
        values_c=[round(float(v), 2) for v in arr.ravel()],
    )


def analyze_thermal_file(
    raw_bytes: bytes,
    filename: str,
    calibration: ThermalCalibrationApplied,
) -> ThermalAnalysisResponse:
    analysis_id = f"thm_{uuid.uuid4().hex[:12]}"
    out_dir = settings.storage_dir / "thermal" / analysis_id
    out_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(filename or "upload.bin").suffix.lower()
    saved_input = out_dir / f"input{ext or '.bin'}"
    saved_input.write_bytes(raw_bytes)

    warnings: list[str] = []
    camera_model: str | None = None
    is_radiometric = False
    temp_c: np.ndarray | None = None

    # 1) محاولة استخراج بيانات FLIR RJPEG
    if ext in {".jpg", ".jpeg"}:
        flir_res = _try_extract_flir_rjpeg(saved_input)
        if flir_res is not None:
            temp_c, camera_model = flir_res
            is_radiometric = True

    # 2) محاولة استخراج 16-bit / Float Radiometric TIFF
    if temp_c is None and ext in {".tif", ".tiff"}:
        tiff_res = _try_extract_radiometric_tiff(raw_bytes)
        if tiff_res is not None:
            temp_c, camera_model, tiff_warnings = tiff_res
            warnings.extend(tiff_warnings)
            is_radiometric = True

    # 3) بديل صريح للصور العادية غير الإشعاعية (بدون تزييف)
    if temp_c is None:
        img = Image.open(io.BytesIO(raw_bytes)).convert("L")
        gray = np.asarray(img, dtype=np.float32) / 255.0
        # نطاق نسبي حول حرارة الجو للعرض البصري فقط مع وسم واضح أنها غير إشعاعية
        temp_c = (calibration.ambient_temp_c - 5.0) + gray * 20.0
        is_radiometric = False
        warnings.append(
            "Input file does not contain radiometric sensor data (upload 16-bit TIFF or FLIR RJPEG for true °C measurements)."
        )
    else:
        temp_c = _apply_radiometric_correction(
            apparent_c=temp_c,
            emissivity=calibration.emissivity,
            reflected_temp_c=calibration.reflected_temp_c,
        )

    # حفظ خريطة الحرارة PNG
    heatmap_img = _apply_ironbow_colormap(temp_c)
    heatmap_path = out_dir / "heatmap.png"
    heatmap_img.save(heatmap_path, format="PNG")

    finite = temp_c[np.isfinite(temp_c)]
    stats = ThermalStats(
        min_c=round(float(np.min(finite)), 2),
        max_c=round(float(np.max(finite)), 2),
        mean_c=round(float(np.mean(finite)), 2),
        median_c=round(float(np.median(finite)), 2),
        std_c=round(float(np.std(finite)), 2),
    )

    return ThermalAnalysisResponse(
        analysis_id=analysis_id,
        is_radiometric=is_radiometric,
        camera_model=camera_model,
        unit="C",
        calibration_applied=calibration,
        stats=stats,
        histogram_12_bins=_build_12_bin_histogram(finite),
        hotspots=_detect_hotspots(temp_c),
        heatmap_overlay_url=f"/api/v1/thermal/artifacts/{analysis_id}/heatmap.png",
        temperature_grid_downsampled=_downsample_grid(temp_c),
        warnings=warnings,
    )