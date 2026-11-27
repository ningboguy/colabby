"""Model catalog routes (curated presets + custom Hugging Face models)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ..context import AppContext
from ..hf_inspect import inspect_hf_repo
from ..schemas import CreateModelRequest

router = APIRouter(prefix="/api/models", tags=["models"])


class InspectHfRequest(BaseModel):
    """Request body for Hugging Face URL/repo metadata inspection."""

    url_or_repo: str


def _ctx(request: Request) -> AppContext:
    return request.app.state.ctx  # type: ignore[no-any-return]


@router.post("/inspect-hf")
async def inspect_hf_model(request: Request, body: InspectHfRequest) -> dict[str, Any]:
    """Inspect a Hugging Face URL or `owner/repo` and return prefilled model/LoRA metadata."""
    ctx = _ctx(request)
    try:
        return await inspect_hf_repo(body.url_or_repo, hf_token=ctx.settings.hf_token)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to query Hugging Face: {exc}") from exc


@router.get("")
async def list_models(request: Request) -> dict[str, Any]:
    """List all models in the catalog with Drive Vault status."""
    ctx = _ctx(request)
    return {"models": [m.model_dump() for m in ctx.db.list_models()]}


@router.post("")
async def create_model(request: Request, body: CreateModelRequest) -> dict[str, Any]:
    """Add or update a custom Hugging Face model in the catalog."""
    ctx = _ctx(request)
    model = ctx.db.upsert_custom_model(body.model_dump())
    return {"model": model.model_dump()}


@router.delete("/{slug}")
async def delete_model(request: Request, slug: str) -> dict[str, Any]:
    """Delete a custom (non-builtin) model from the catalog."""
    ctx = _ctx(request)
    deleted = ctx.db.delete_custom_model(slug)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Custom model not found (built-in catalog presets cannot be deleted).",
        )
    return {"deleted": True, "slug": slug}
