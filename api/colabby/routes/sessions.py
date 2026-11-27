"""Colab runtime session lifecycle, SSE log streaming, and Kill Switch routes."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, cast

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..context import AppContext
from ..orchestrator import OrchestratorError
from ..schemas import StartSessionRequest, UpdateLifecycleRequest

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


def _ctx(request: Request) -> AppContext:
    return cast(AppContext, request.app.state.ctx)


@router.get("")
async def list_sessions(request: Request, limit: int = 50) -> dict[str, Any]:
    """List recent Colab sessions."""
    ctx = _ctx(request)
    return {"sessions": [s.model_dump() for s in ctx.db.list_sessions(limit=limit)]}


@router.post("/start")
async def start_session(request: Request, body: StartSessionRequest) -> dict[str, Any]:
    """Allocate a Colab GPU runtime and serve the requested LLM."""
    ctx = _ctx(request)
    try:
        session = await ctx.orchestrator.start_llm_session(body)
    except OrchestratorError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"session": session.model_dump()}


@router.post("/kill-all")
async def kill_all_sessions(request: Request) -> dict[str, Any]:
    """Emergency Kill Switch: stop all tunnels & Colab sessions and verify 0.00 CU/hr."""
    ctx = _ctx(request)
    summary = await ctx.orchestrator.emergency_kill_all()
    return dict(summary)


@router.get("/{session_id}")
async def get_session(request: Request, session_id: str) -> dict[str, Any]:
    """Get details for a single session."""
    ctx = _ctx(request)
    session = ctx.db.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session": session.model_dump()}


@router.patch("/{session_id}/lifecycle")
async def update_lifecycle(
    request: Request, session_id: str, body: UpdateLifecycleRequest
) -> dict[str, Any]:
    """Switch between `keep_running` and `idle_auto_stop` or update caps."""
    ctx = _ctx(request)
    try:
        session = await ctx.orchestrator.update_lifecycle(session_id, body)
    except OrchestratorError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"session": session.model_dump()}


@router.post("/{session_id}/save-to-drive")
async def save_session_to_drive(request: Request, session_id: str) -> dict[str, Any]:
    """Persist an ephemerally downloaded model from a running GPU VM to Google Drive."""
    ctx = _ctx(request)
    try:
        session = await ctx.orchestrator.save_active_model_to_drive(session_id)
    except OrchestratorError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"session": session.model_dump()}


@router.post("/{session_id}/stop")
async def stop_session(request: Request, session_id: str) -> dict[str, Any]:
    """Stop a specific Colab session cleanly."""
    ctx = _ctx(request)
    try:
        session = await ctx.orchestrator.stop_session(session_id)
    except OrchestratorError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"session": session.model_dump()}


@router.get("/{session_id}/logs")
async def get_session_logs(request: Request, session_id: str, after_id: int = 0) -> dict[str, Any]:
    """Fetch persisted logs for a session."""
    ctx = _ctx(request)
    logs = ctx.db.get_logs(session_id, after_id=after_id)
    return {"logs": [entry.model_dump() for entry in logs]}


@router.get("/{session_id}/logs/stream")
async def stream_session_logs(
    request: Request, session_id: str, after_id: int = 0
) -> StreamingResponse:
    """Stream persisted and live session logs over Server-Sent Events."""
    ctx = _ctx(request)
    if ctx.db.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")

    queue = ctx.orchestrator.subscribe_logs(session_id)
    backlog = ctx.db.get_logs(session_id, after_id=after_id)

    async def event_stream() -> AsyncIterator[str]:
        last_sent = after_id
        try:
            for item in backlog:
                last_sent = max(last_sent, item.id)
                yield f"data: {json.dumps(item.model_dump())}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                    if item.id <= last_sent:
                        continue
                    last_sent = item.id
                    yield f"data: {json.dumps(item.model_dump())}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            ctx.orchestrator.unsubscribe_logs(session_id, queue)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
