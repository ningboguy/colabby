"""Image & Video generation routes (workflow presets, uploads, jobs, local outputs)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast
import uuid

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from ..context import AppContext
from ..media.service import MediaConflictError
from ..media.workflows import list_workflow_presets
from ..schemas import CreateMediaJobRequest

router = APIRouter(prefix="/api/media", tags=["media"])

_ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _ctx(request: Request) -> AppContext:
    return cast(AppContext, request.app.state.ctx)


@router.get("/workflows")
async def get_media_workflows(request: Request) -> dict[str, Any]:
    """List built-in image/video workflow presets and active media session state."""
    ctx = _ctx(request)
    active_media = ctx.orchestrator.get_active_media_session()
    active_llm = ctx.orchestrator.get_active_llm_session()
    return {
        "workflows": [w.model_dump() for w in list_workflow_presets()],
        "active_media_session": active_media.model_dump() if active_media else None,
        "active_llm_session": active_llm.model_dump() if active_llm else None,
        "comfy_url": f"http://127.0.0.1:{ctx.settings.tunnel_local_port}",
    }


@router.post("/uploads")
async def upload_media_image(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload a reference / start-frame image for I2I or I2V workflows."""
    ctx = _ctx(request)
    raw_name = Path(file.filename or "image.png").name
    ext = Path(raw_name).suffix.lower()
    if ext not in _ALLOWED_IMAGE_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format '{ext}'. Allowed: png, jpg, jpeg, webp.",
        )

    safe_stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in Path(raw_name).stem)
    stored_name = f"{uuid.uuid4().hex[:8]}_{safe_stem[:40] or 'ref'}{ext}"
    dest = ctx.media.resolve_input_file(stored_name)
    max_bytes = max(1, int(ctx.settings.colabby_max_upload_mb)) * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded image exceeds maximum size ({ctx.settings.colabby_max_upload_mb} MiB).",
        )
    dest.write_bytes(content)
    return {"filename": stored_name, "url": f"/api/media/uploads/{stored_name}"}


@router.get("/uploads/{filename}")
async def serve_uploaded_image(request: Request, filename: str) -> FileResponse:
    """Serve an uploaded local reference image safely."""
    ctx = _ctx(request)
    try:
        path = ctx.media.resolve_input_file(filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Uploaded file not found")
    return FileResponse(path)


@router.get("/jobs")
async def list_media_jobs(request: Request, limit: int = 50) -> dict[str, Any]:
    """List recent image/video generation jobs."""
    ctx = _ctx(request)
    return {"jobs": [j.model_dump() for j in ctx.db.list_media_jobs(limit=limit)]}


@router.get("/jobs/{job_id}")
async def get_media_job(request: Request, job_id: str) -> dict[str, Any]:
    """Fetch status and outputs for a single media job."""
    ctx = _ctx(request)
    job = ctx.db.get_media_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Media job not found")
    return {"job": job.model_dump()}


@router.post("/jobs")
async def create_media_job(request: Request, body: CreateMediaJobRequest) -> dict[str, Any]:
    """Queue an image or video generation job on Colab ComfyUI."""
    ctx = _ctx(request)
    try:
        job = await ctx.media.enqueue_job(body)
    except MediaConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"job": job.model_dump()}


@router.post("/jobs/{job_id}/cancel")
async def cancel_media_job(request: Request, job_id: str) -> dict[str, Any]:
    """Cancel a queued or running media job."""
    ctx = _ctx(request)
    try:
        job = await ctx.media.cancel_job(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"job": job.model_dump()}


@router.delete("/jobs/{job_id}")
async def delete_media_job(request: Request, job_id: str) -> dict[str, Any]:
    """Delete a media job and its generated output files."""
    ctx = _ctx(request)
    deleted = ctx.media.delete_job(job_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Media job not found")
    return {"deleted": True}


@router.get("/files/{job_id}/{filename}")
async def serve_generated_file(request: Request, job_id: str, filename: str) -> FileResponse:
    """Serve a generated local image or video output safely."""
    ctx = _ctx(request)
    try:
        path = ctx.media.resolve_output_file(job_id, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Output file not found")
    return FileResponse(path)
