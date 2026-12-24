from __future__ import annotations

import shlex
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import trimesh
from PIL import Image

from app.config import settings
from app.schemas import (
    BoundingBoxMeters,
    MeshStats,
    ReconstructionJobCreated,
    ReconstructionJobError,
    ReconstructionJobState,
    ReconstructionResult,
)

GLB_MAGIC = b"glTF"


@dataclass
class _JobRecord:
    state: ReconstructionJobState
    cancel_event: threading.Event = field(default_factory=threading.Event)
    process: subprocess.Popen | None = None


class ReconstructionManager:
    def __init__(self, max_workers: int = 2) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, _JobRecord] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    def create_job(
        self,
        *,
        project_id: str,
        scan_id: str,
        quality: Literal["draft", "standard", "high"],
        target_scale_m: float | None,
        uploaded_files: list[tuple[str, bytes]],
    ) -> ReconstructionJobCreated:
        job_id = f"rec_{uuid.uuid4().hex[:12]}"
        job_dir = settings.storage_dir / "jobs" / job_id
        input_dir = job_dir / "inputs"
        input_dir.mkdir(parents=True, exist_ok=True)

        for idx, (fname, data) in enumerate(uploaded_files):
            safe_name = Path(fname or f"img_{idx}.jpg").name
            (input_dir / f"{idx:03d}_{safe_name}").write_bytes(data)

        created_at = datetime.now(timezone.utc).isoformat()
        estimated = {"draft": 15, "standard": 45, "high": 120}.get(quality, 45)

        record = _JobRecord(
            state=ReconstructionJobState(
                job_id=job_id,
                status="queued",
                progress_pct=0,
                stage_message="Queued for reconstruction",
            )
        )
        with self._lock:
            self._jobs[job_id] = record

        self._executor.submit(
            self._run_job,
            job_id,
            job_dir,
            input_dir,
            quality,
            target_scale_m,
        )

        return ReconstructionJobCreated(
            job_id=job_id,
            status="queued",
            estimated_seconds=estimated,
            created_at=created_at,
        )

    def get_job(self, job_id: str) -> ReconstructionJobState | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            return rec.state.model_copy(deep=True) if rec else None

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec:
                return False
            rec.cancel_event.set()
            if rec.process and rec.process.poll() is None:
                rec.process.terminate()
            if rec.state.status not in {"completed", "failed", "cancelled"}:
                rec.state.status = "cancelled"
                rec.state.stage_message = "Cancelled by user"
            return True

    def _update(self, job_id: str, **kwargs) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec or rec.state.status == "cancelled":
                return
            for k, v in kwargs.items():
                setattr(rec.state, k, v)

    def _is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            rec = self._jobs.get(job_id)
            return bool(rec and rec.cancel_event.is_set())

    def _run_job(
        self,
        job_id: str,
        job_dir: Path,
        input_dir: Path,
        quality: str,
        target_scale_m: float | None,
    ) -> None:
        t0 = time.perf_counter()
        raw_glb = job_dir / "raw_model.glb"
        final_glb = job_dir / "model.glb"
        preview_png = job_dir / "preview.png"

        try:
            if self._is_cancelled(job_id):
                return

            self._update(job_id, status="preprocessing", progress_pct=15, stage_message="Validating uploaded media")
            image_paths = sorted(p for p in input_dir.iterdir() if p.is_file())
            if not image_paths:
                raise RuntimeError("No input files found for reconstruction.")

            # إنشاء صورة معاينة من أول صورة مرفوعة
            try:
                with Image.open(image_paths[0]) as im:
                    im.convert("RGB").thumbnail((512, 512))
                    im.save(preview_png, format="PNG")
            except Exception:
                preview_png = None

            if self._is_cancelled(job_id):
                return

            self._update(job_id, status="reconstructing", progress_pct=45, stage_message="Running 3D reconstruction engine")

            if settings.recon_engine == "command":
                if not settings.recon_command_template.strip():
                    raise RuntimeError("RECON_COMMAND_TEMPLATE is empty while RECON_ENGINE=command.")
                engine_name = self._run_external_command(job_id, input_dir, raw_glb, quality)
            else:
                engine_name = self._build_relief_test_glb(image_paths[0], raw_glb, quality)

            if self._is_cancelled(job_id):
                return

            self._update(job_id, status="texturing", progress_pct=82, stage_message="Computing metric stats & exporting GLB")
            mesh_stats = self._finalize_and_measure_glb(raw_glb, final_glb, target_scale_m)

            elapsed = round(time.perf_counter() - t0, 2)
            self._update(
                job_id,
                status="completed",
                progress_pct=100,
                stage_message="Reconstruction completed",
                result=ReconstructionResult(
                    glb_url=f"/api/v1/artifacts/{job_id}/model.glb",
                    preview_image_url=f"/api/v1/artifacts/{job_id}/preview.png" if preview_png else None,
                    mesh_stats=mesh_stats,
                    engine_name=engine_name,
                    processing_time_s=elapsed,
                ),
            )
        except Exception as exc:
            if self._is_cancelled(job_id):
                return
            self._update(
                job_id,
                status="failed",
                stage_message="Reconstruction failed",
                error=ReconstructionJobError(code="RECONSTRUCTION_ERROR", message=str(exc)),
            )

    def _run_external_command(self, job_id: str, input_dir: Path, output_glb: Path, quality: str) -> str:
        cmd_str = settings.recon_command_template.format(
            input_dir=str(input_dir),
            output_glb=str(output_glb),
            quality=quality,
        )
        args = shlex.split(cmd_str)
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].process = proc

        _, stderr = proc.communicate()
        if self._is_cancelled(job_id):
            raise RuntimeError("Job cancelled")
        if proc.returncode != 0 or not output_glb.exists():
            raise RuntimeError(f"External reconstruction engine failed: {stderr.strip()[:400]}")
        return f"external_cli:{Path(args[0]).name}"

    def _build_relief_test_glb(self, first_image: Path, output_glb: Path, quality: str) -> str:
        """
        وضع اختباري سريع يعمل على CPU فقط: يبني مجسم بارز (Heightfield Relief) من الصورة المرفوعة نفسها
        للتحقق من دورة الاتصال الكاملة (Upload -> Polling -> GLB -> Three.js) قبل ربط محرك GPU.
        """
        grid_size = {"draft": 48, "standard": 72, "high": 100}.get(quality, 72)
        img = Image.open(first_image).convert("RGB")
        aspect = img.width / max(img.height, 1)
        gray = np.asarray(img.convert("L").resize((grid_size, grid_size)), dtype=np.float32) / 255.0

        xs = np.linspace(-0.5 * aspect, 0.5 * aspect, grid_size)
        ys = np.linspace(0.5, -0.5, grid_size)
        xx, yy = np.meshgrid(xs, ys)
        zz = gray * 0.12  # عمق نسبي من تباين الصورة

        vertices = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
        faces = []
        for r in range(grid_size - 1):
            for c in range(grid_size - 1):
                i0 = r * grid_size + c
                i1 = i0 + 1
                i2 = i0 + grid_size
                i3 = i2 + 1
                faces.append([i0, i2, i1])
                faces.append([i1, i2, i3])

        uv_u = np.linspace(0.0, 1.0, grid_size)
        uv_v = np.linspace(1.0, 0.0, grid_size)
        uu, vv = np.meshgrid(uv_u, uv_v)
        uvs = np.column_stack([uu.ravel(), vv.ravel()])

        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=img.resize((512, 512)),
            metallicFactor=0.05,
            roughnessFactor=0.85,
        )
        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=np.array(faces, dtype=np.int64),
            visual=trimesh.visual.TextureVisuals(uv=uvs, material=material),
            process=False,
        )
        mesh.export(output_glb, file_type="glb")
        return "cpu_relief_preview_test"

    def _finalize_and_measure_glb(
        self,
        raw_glb: Path,
        final_glb: Path,
        target_scale_m: float | None,
    ) -> MeshStats:
        data = raw_glb.read_bytes()
        if len(data) < 12 or data[:4] != GLB_MAGIC:
            raise RuntimeError("Generated artifact is not a valid binary GLB file (missing glTF header).")

        scene_or_mesh = trimesh.load(raw_glb, file_type="glb")
        if isinstance(scene_or_mesh, trimesh.Scene):
            geoms = list(scene_or_mesh.geometry.values())
            if not geoms:
                raise RuntimeError("Loaded GLB contains no geometry.")
            combined = trimesh.util.concatenate(geoms)
        else:
            combined = scene_or_mesh

        extents = combined.extents.astype(float)
        max_dim = float(np.max(extents)) if extents.size == 3 else 0.0
        is_metric_scaled = False

        if target_scale_m is not None and target_scale_m > 0 and max_dim > 1e-9:
            scale_factor = target_scale_m / max_dim
            scene_or_mesh.apply_scale(scale_factor)
            combined.apply_scale(scale_factor)
            extents = combined.extents.astype(float)
            is_metric_scaled = True

        scene_or_mesh.export(final_glb, file_type="glb")

        volume = float(combined.volume) if combined.is_watertight else None
        area = float(combined.area)

        return MeshStats(
            vertices=int(len(combined.vertices)),
            faces=int(len(combined.faces)),
            bounding_box_m=BoundingBoxMeters(
                width=round(float(extents[0]), 4),
                height=round(float(extents[1]), 4),
                depth=round(float(extents[2]), 4),
            ),
            surface_area_m2=round(area, 4),
            volume_m3=round(abs(volume), 6) if volume is not None else None,
            is_metric_scaled=is_metric_scaled,
        )


reconstruction_manager = ReconstructionManager()