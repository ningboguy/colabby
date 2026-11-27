"""DeepSeek Harness (`dsh`), MCP config, and client snippet routes."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, cast

from fastapi import APIRouter, HTTPException, Request

from ..context import AppContext
from ..schemas import DshSyncRequest

router = APIRouter(prefix="/api/harness", tags=["harness"])


def _ctx(request: Request) -> AppContext:
    return cast(AppContext, request.app.state.ctx)


@router.get("/dsh")
async def get_dsh_status(request: Request, profile: str | None = None) -> dict[str, Any]:
    """Return DeepSeek Harness integration status, Node floor check, and patch preview."""
    ctx = _ctx(request)
    models = ctx.db.list_models()
    return dict(ctx.dsh.get_status(models, profile=profile))


@router.post("/dsh/sync")
async def sync_dsh_profile(request: Request, body: DshSyncRequest) -> dict[str, Any]:
    """Write Colabby provider entry into `$DSH_HOME/profiles/<profile>/cordis.patch.yml`."""
    ctx = _ctx(request)
    models = ctx.db.list_models()
    if body.model_slugs:
        allowed = set(body.model_slugs)
        models = [m for m in models if m.slug in allowed]
    path = ctx.dsh.sync_profile(models, profile=body.profile)
    return {"synced": True, "patch_path": str(path)}


@router.post("/dsh/launch")
async def launch_dsh_web(request: Request) -> dict[str, Any]:
    """Start `dsh web --no-open` locally."""
    ctx = _ctx(request)
    try:
        return dict(ctx.dsh.launch_web())
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/dsh/stop")
async def stop_dsh_web(request: Request) -> dict[str, Any]:
    """Stop the Colabby-managed `dsh web` process."""
    ctx = _ctx(request)
    return dict(ctx.dsh.stop_web())


@router.get("/snippets")
async def get_snippets(request: Request) -> dict[str, Any]:
    """Return copy-pasteable config snippets for dsh, Claude Code, OpenAI SDK, and MCP."""
    ctx = _ctx(request)
    active = ctx.orchestrator.get_active_llm_session()
    active_slug = active.model_slug if active else None
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    mcp_cmd = {
        "command": sys.executable,
        "args": ["-m", "colabby.harness.mcp_server"],
        "env": {
            "PYTHONPATH": str(project_root / "api"),
            "COLABBY_URL": f"http://{ctx.settings.colabby_host}:{ctx.settings.colabby_port}",
            "COLABBY_API_KEY": ctx.settings.colabby_api_key,
        },
    }
    return {
        "active_model": active_slug,
        "snippets": ctx.dsh.client_snippets(active_slug),
        "mcp_server": mcp_cmd,
    }
