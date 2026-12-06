"""System health, status, CU history, and environment doctor routes."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Request

from ..context import AppContext
from ..doctor import run_environment_doctor
from ..schemas import EngineType, RuntimeSettingsPatch, SessionKind, SessionStatus


def _ctx(request: Request) -> AppContext:
    return request.app.state.ctx  # type: ignore[no-any-return]


router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    """Basic healthcheck endpoint."""
    ctx = _ctx(request)
    return {
        "ok": True,
        "mode": "mock" if ctx.provider.is_mock else "real",
        "gpu_real_enabled": ctx.settings.gpu_real_enabled,
    }


@router.get("/system/status")
async def system_status(request: Request, refresh: bool = False) -> dict[str, Any]:
    """Return overall system status, active GPU session, tunnel health, and CU usage."""
    ctx = _ctx(request)
    active_llm = ctx.orchestrator.get_active_llm_session()
    active_media = ctx.orchestrator.get_active_media_session()
    active_gpu = active_llm or active_media
    cli_warning = ""
    try:
        usage, live_sessions = await ctx.orchestrator.get_cached_usage_and_sessions(force=refresh)
        cu_balance = usage.balance
        cu_rate_hourly = usage.rate_hourly
        live_count = len(live_sessions)
    except Exception as exc:
        cu_balance = 0.0
        cu_rate_hourly = active_gpu.cu_rate_hourly if active_gpu else 0.0
        live_count = 1 if active_gpu else 0
        cli_warning = str(exc)

    return {
        "mode": "mock" if ctx.provider.is_mock else "real",
        "gpu_real_enabled": ctx.settings.gpu_real_enabled,
        "gateway_url": ctx.settings.public_gateway_base_url,
        "anthropic_url": ctx.settings.public_anthropic_base_url,
        "tunnel_healthy": ctx.tunnel.healthy,
        "active_llm_session": active_llm.model_dump() if active_llm else None,
        "active_media_session": active_media.model_dump() if active_media else None,
        "active_gpu_session": active_gpu.model_dump() if active_gpu else None,
        "active_prep_sessions": [
            s.model_dump() for s in ctx.db.get_active_sessions(SessionKind.PREP)
        ],
        "cu_balance": cu_balance,
        "cu_rate_hourly": cu_rate_hourly,
        "live_colab_sessions": live_count,
        "cli_warning": cli_warning,
        "auto_start_on_request": ctx.orchestrator.is_auto_start_enabled(),
        "auth_enforced": ctx.settings.auth_enforced,
        "defaults": {
            "idle_timeout_min": ctx.settings.default_idle_timeout_min,
            "max_duration_min": ctx.settings.default_max_duration_min,
            "cu_budget_cap": ctx.settings.default_cu_budget_cap,
        },
    }


@router.patch("/system/settings")
async def update_system_settings(request: Request, body: RuntimeSettingsPatch) -> dict[str, Any]:
    """Update runtime gateway settings (such as scale-from-zero auto-boot)."""
    ctx = _ctx(request)
    if body.auto_start_on_request is not None:
        ctx.orchestrator.set_auto_start_enabled(body.auto_start_on_request)
    return {
        "auto_start_on_request": ctx.orchestrator.is_auto_start_enabled(),
    }


@router.get("/system/doctor")
async def system_doctor(request: Request) -> dict[str, Any]:
    """Inspect local dependencies (Python 3.11, colab CLI, rclone, ssh, Node, dsh)."""
    ctx = _ctx(request)
    checks = await asyncio.to_thread(run_environment_doctor, ctx.settings, ctx.vault)
    return {"checks": [c.model_dump() for c in checks]}


@router.get("/system/runtime-metrics")
async def runtime_metrics(request: Request) -> dict[str, Any]:
    """Return live Colab VM CPU, System RAM, GPU VRAM, and Disk metrics for the active GPU."""
    ctx = _ctx(request)
    active = ctx.orchestrator.get_active_gpu_session()
    if active is None or active.status != SessionStatus.RUNNING or not ctx.tunnel.healthy:
        return {"available": False, "session_id": active.id if active else None, "metrics": None}
    metrics = await ctx.tunnel.fetch_runtime_metrics(
        is_comfyui=(active.engine == EngineType.COMFYUI)
    )
    return {
        "available": metrics is not None,
        "session_id": active.id,
        "metrics": metrics,
    }


@router.get("/cu/history")
async def cu_history(request: Request, limit: int = 100) -> dict[str, Any]:
    """List recorded Compute Unit snapshots."""
    ctx = _ctx(request)
    return {"snapshots": ctx.db.list_cu_snapshots(limit=limit)}
