from typing import Any, Literal
from pydantic import BaseModel, Field


class ApiErrorDetail(BaseModel):
    code: str
    message: str
    details: Any | None = None


class ApiErrorEnvelope(BaseModel):
    error: ApiErrorDetail


class CapabilitiesInfo(BaseModel):
    reconstruction_3d: bool
    radiometric_thermal: bool
    material_ai: bool = False
    gpu_available: bool
    gpu_name: str | None = None


class FastApiHealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    capabilities: CapabilitiesInfo
    max_upload_mb: int


class ReconstructionJobCreated(BaseModel):
    job_id: str
    status: Literal["queued"] = "queued"
    estimated_seconds: int | None = None
    created_at: str


ReconstructionJobStatus = Literal[
    "queued",
    "preprocessing",
    "reconstructing",
    "texturing",
    "completed",
    "failed",
    "cancelled",
]


class BoundingBoxMeters(BaseModel):
    width: float
    height: float
    depth: float


class MeshStats(BaseModel):
    vertices: int
    faces: int
    bounding_box_m: BoundingBoxMeters
    surface_area_m2: float | None = None
    volume_m3: float | None = None
    is_metric_scaled: bool


class ReconstructionResult(BaseModel):
    glb_url: str
    preview_image_url: str | None = None
    mesh_stats: MeshStats
    engine_name: str | None = None
    processing_time_s: float | None = None


class ReconstructionJobError(BaseModel):
    code: str
    message: str


class ReconstructionJobState(BaseModel):
    job_id: str
    status: ReconstructionJobStatus
    progress_pct: float = Field(ge=0, le=100)
    stage_message: str | None = None
    error: ReconstructionJobError | None = None
    result: ReconstructionResult | None = None


class ThermalCalibrationApplied(BaseModel):
    emissivity: float = Field(ge=0.05, le=1.0)
    ambient_temp_c: float
    reflected_temp_c: float
    distance_m: float
    relative_humidity_pct: float = Field(ge=0.0, le=100.0)


class ThermalStats(BaseModel):
    min_c: float
    max_c: float
    mean_c: float
    median_c: float | None = None
    std_c: float | None = None


class ThermalHistogramBin(BaseModel):
    bin_index: int
    range_min_c: float
    range_max_c: float
    count: int
    ratio: float


class ThermalHotspot(BaseModel):
    x_norm: float
    y_norm: float
    temp_c: float
    label: str | None = None


class DownsampledTemperatureGrid(BaseModel):
    width: int
    height: int
    values_c: list[float]


class ThermalAnalysisResponse(BaseModel):
    analysis_id: str
    is_radiometric: bool
    camera_model: str | None = None
    unit: Literal["C"] = "C"
    calibration_applied: ThermalCalibrationApplied
    stats: ThermalStats
    histogram_12_bins: list[ThermalHistogramBin]
    hotspots: list[ThermalHotspot]
    heatmap_overlay_url: str | None = None
    temperature_grid_downsampled: DownsampledTemperatureGrid | None = None
    warnings: list[str] = Field(default_factory=list)