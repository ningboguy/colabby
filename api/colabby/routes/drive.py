"""Google Drive Vault routes (2 TB quota, artifacts, CPU prep jobs)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from ..context import AppContext
from ..drive.vault import DriveError
from ..orchestrator import OrchestratorError

router = APIRouter(prefix="/api/drive", tags=["drive"])


def _ctx(request: Request) -> AppContext:
    return request.app.state.ctx  # type: ignore[no-any-return]


@router.get("/status")
async def drive_status(request: Request, refresh: bool = False) -> dict[str, Any]:
    """Inspect Google Drive Vault quota and cached model/binary artifacts."""
    ctx = _ctx(request)
    try:
        quota = await ctx.vault.get_quota(force=refresh)
        artifacts = await ctx.vault.refresh_artifacts(force=refresh)
    except DriveError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "quota": quota.model_dump(),
        "artifacts": [a.model_dump() for a in artifacts],
    }


@router.post("/prep/{slug}")
async def start_drive_prep(request: Request, slug: str) -> dict[str, Any]:
    """Launch a cheap CPU Colab session to download & cache `slug` into Google Drive."""
    ctx = _ctx(request)
    try:
        session = await ctx.orchestrator.start_prep_session(slug)
    except OrchestratorError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"session": session.model_dump()}


@router.delete("/artifacts/{slug}")
async def delete_drive_artifact(request: Request, slug: str) -> dict[str, Any]:
    """Delete cached weights/artifact for `slug` from Google Drive Vault."""
    ctx = _ctx(request)
    deleted = await ctx.vault.delete_artifact(slug)
    return {"deleted": deleted, "slug": slug}
