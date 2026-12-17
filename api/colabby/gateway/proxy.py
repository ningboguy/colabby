"""Unified local OpenAI & Anthropic gateway proxy forwarding to the active tunnel."""

from __future__ import annotations

import base64
import json
import re
import time
from typing import TYPE_CHECKING, Any, AsyncIterator

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
import httpx

from ..orchestrator import OrchestratorError, SessionOrchestrator
from ..schemas import CreateMediaJobRequest, MediaJobStatus, SessionRecord, SessionStatus
from .anthropic_compat import (
    anthropic_to_openai_request,
    openai_stream_to_anthropic_sse,
    openai_to_anthropic_response,
)

if TYPE_CHECKING:
    from ..media.service import MediaService


_CTX_MAX_RE = re.compile(r"maximum context length is\s+(\d+)\s+tokens?", re.IGNORECASE)
_CTX_PROMPT_RES = (
    # Project Maya: "prompt (11271 tokens) + max tokens (128000) exceeds the context"
    re.compile(r"prompt\s*\(\s*(\d+)\s+tokens?\s*\)", re.IGNORECASE),
    # vLLM: "11271 in the messages, 128000 in the completion" / "11271 input tokens"
    re.compile(r"(\d+)\s+(?:in the messages|input tokens?)", re.IGNORECASE),
)


def _clamp_max_tokens_for_context_error(
    payload: dict[str, Any],
    err_bytes: bytes,
    session_context_length: int = 0,
) -> dict[str, Any] | None:
    """Return a copy of `payload` with clamped max_tokens if upstream failed due to max_tokens overflow."""
    token_keys = [
        k
        for k in ("max_tokens", "max_completion_tokens")
        if isinstance(payload.get(k), int) and not isinstance(payload.get(k), bool) and payload[k] > 0
    ]
    if not token_keys:
        return None

    text = err_bytes.decode("utf-8", errors="replace")
    low = text.lower()
    if (
        "context_length_exceeded" not in low
        and "exceeds the context" not in low
        and "maximum context length" not in low
    ):
        return None

    max_match = _CTX_MAX_RE.search(text)
    max_ctx = int(max_match.group(1)) if max_match else int(session_context_length or 0)
    if max_ctx <= 0:
        return None

    prompt_tokens: int | None = None
    for pattern in _CTX_PROMPT_RES:
        m = pattern.search(text)
        if m:
            prompt_tokens = int(m.group(1))
            break

    if prompt_tokens is not None:
        if prompt_tokens >= max_ctx:
            return None
        raw_avail = max_ctx - prompt_tokens
        available = max(1, raw_avail - 16) if raw_avail > 32 else max(1, raw_avail)
    else:
        # Fallback when an engine reports context_length_exceeded without prompt token counts.
        est_prompt = max(1024, len(json.dumps(payload)) // 3)
        if est_prompt >= max_ctx:
            return None
        available = max(256, max_ctx - est_prompt)

    clamped = dict(payload)
    changed = False
    for k in token_keys:
        if int(payload[k]) > available:
            clamped[k] = available
            changed = True
    return clamped if changed else None


def _resolve_image_workflow(req_model: str) -> str:
    low = req_model.strip().lower()
    if not low:
        return "flux-schnell-t2i"
    if "qwen" in low and "edit" in low:
        return "qwen-image-2.1-edit"
    if "qwen" in low and "rgba" in low:
        return "qwen-image-2.1-rgba"
    if "qwen" in low:
        return "qwen-image-2.1-t2i"
    if "krea" in low and "raw" in low:
        return "krea2-raw-t2i"
    if "krea" in low:
        return "krea2-turbo-t2i"
    if "dev" in low:
        return "flux-dev-t2i"
    return "flux-schnell-t2i"


def create_gateway_router(
    orchestrator: SessionOrchestrator,
    media_service: MediaService | None = None,
) -> APIRouter:
    """Create the `/v1` proxy router backed by the active Colab tunnel."""
    router = APIRouter(prefix="/v1", tags=["gateway"])

    def _active_running() -> SessionRecord | None:
        sess = orchestrator.get_active_llm_session()
        if sess is None or sess.status != SessionStatus.RUNNING:
            return None
        return sess

    def _offline_response(detail: str | None = None) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "message": detail
                    or (
                        "No active Colabby GPU session is running. "
                        f"Start a model from the Colabby UI ({orchestrator.settings.public_base_url}), "
                        "enable Auto-Boot, or use MCP."
                    ),
                    "type": "colabby_gpu_offline",
                    "code": "gpu_offline",
                }
            },
        )

    async def _acquire_llm_session(
        requested_model: str | None,
    ) -> tuple[SessionRecord | None, JSONResponse | None]:
        sess = _active_running()
        if sess is not None:
            return sess, None
        if not orchestrator.is_auto_start_enabled():
            return None, _offline_response()
        try:
            booted = await orchestrator.ensure_llm_ready(requested_model)
            return booted, None
        except OrchestratorError as exc:
            return None, _offline_response(f"Scale-from-zero auto-boot failed: {exc}")

    @router.get("/models")
    async def list_models() -> Response:
        sess = _active_running()
        if sess is None:
            if orchestrator.is_auto_start_enabled():
                catalog_llms = [
                    {
                        "id": m.slug,
                        "object": "model",
                        "created": 0,
                        "owned_by": "colabby-autostart",
                    }
                    for m in orchestrator.db.list_models()
                    if m.engine.value != "comfyui"
                ]
                return JSONResponse({"object": "list", "data": catalog_llms})
            return JSONResponse({"object": "list", "data": []})
        try:
            async with orchestrator.tunnel.make_client(timeout=10.0) as client:
                upstream = await client.get("/v1/models")
                return Response(
                    content=upstream.content,
                    status_code=upstream.status_code,
                    media_type=upstream.headers.get("content-type", "application/json"),
                )
        except httpx.HTTPError as exc:
            return JSONResponse(
                status_code=502,
                content={"error": {"message": f"Tunnel unreachable: {exc}", "type": "bad_gateway"}},
            )

    async def _proxy_post(request: Request, upstream_path: str) -> Response:
        raw_body = await request.body()
        parsed: dict[str, Any] = {}
        is_stream = False
        try:
            loaded = json.loads(raw_body or b"{}")
            if isinstance(loaded, dict):
                parsed = loaded
                is_stream = bool(parsed.get("stream"))
        except ValueError:
            is_stream = False

        req_model = str(parsed.get("model") or "") if parsed else None
        sess, err_resp = await _acquire_llm_session(req_model)
        if err_resp is not None or sess is None:
            return err_resp or _offline_response()

        headers = {"Content-Type": request.headers.get("content-type", "application/json")}

        if is_stream:
            orchestrator.begin_request(sess.id)
            client = orchestrator.tunnel.make_client(timeout=httpx.Timeout(300.0, connect=10.0))
            req = client.build_request("POST", upstream_path, content=raw_body, headers=headers)
            try:
                upstream = await client.send(req, stream=True)
                if upstream.status_code == 400 and parsed:
                    err_bytes = await upstream.aread()
                    await upstream.aclose()
                    clamped = _clamp_max_tokens_for_context_error(
                        parsed, err_bytes, sess.context_length
                    )
                    if clamped is not None:
                        retry_body = json.dumps(clamped).encode("utf-8")
                        retry_req = client.build_request(
                            "POST", upstream_path, content=retry_body, headers=headers
                        )
                        upstream = await client.send(retry_req, stream=True)
                    else:
                        orchestrator.end_request(sess.id)
                        await client.aclose()
                        return Response(
                            content=err_bytes,
                            status_code=400,
                            media_type=upstream.headers.get("content-type", "application/json"),
                        )
            except httpx.HTTPError as exc:
                orchestrator.end_request(sess.id)
                await client.aclose()
                return JSONResponse(
                    status_code=502,
                    content={"error": {"message": f"Tunnel error: {exc}", "type": "bad_gateway"}},
                )

            async def stream_iter() -> AsyncIterator[bytes]:
                try:
                    async for chunk in upstream.aiter_bytes():
                        yield chunk
                finally:
                    orchestrator.end_request(sess.id)
                    await upstream.aclose()
                    await client.aclose()

            return StreamingResponse(
                stream_iter(),
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type", "text/event-stream"),
            )

        try:
            async with orchestrator.track_request(sess.id):
                async with orchestrator.tunnel.make_client(
                    timeout=httpx.Timeout(300.0, connect=10.0)
                ) as client:
                    upstream = await client.post(upstream_path, content=raw_body, headers=headers)
                    if upstream.status_code == 400 and parsed:
                        clamped = _clamp_max_tokens_for_context_error(
                            parsed, upstream.content, sess.context_length
                        )
                        if clamped is not None:
                            retry_body = json.dumps(clamped).encode("utf-8")
                            upstream = await client.post(
                                upstream_path, content=retry_body, headers=headers
                            )
                    return Response(
                        content=upstream.content,
                        status_code=upstream.status_code,
                        media_type=upstream.headers.get("content-type", "application/json"),
                    )
        except httpx.HTTPError as exc:
            return JSONResponse(
                status_code=502,
                content={"error": {"message": f"Tunnel error: {exc}", "type": "bad_gateway"}},
            )

    @router.post("/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await _proxy_post(request, "/v1/chat/completions")

    @router.post("/completions")
    async def completions(request: Request) -> Response:
        return await _proxy_post(request, "/v1/completions")

    @router.post("/messages")
    async def anthropic_messages(request: Request) -> Response:
        raw_body = await request.body()
        try:
            body = json.loads(raw_body or b"{}")
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={
                    "type": "error",
                    "error": {"type": "invalid_request_error", "message": "Invalid JSON"},
                },
            )

        requested_model = str(body.get("model") or "")
        sess, err_resp = await _acquire_llm_session(requested_model)
        if err_resp is not None or sess is None:
            return err_resp or _offline_response()

        force_translate = request.headers.get("x-colabby-translate-anthropic") == "1"
        if orchestrator.provider.is_mock and not force_translate and not body.get("stream"):
            async with orchestrator.track_request(sess.id):
                async with orchestrator.tunnel.make_client(timeout=30.0) as client:
                    upstream = await client.post(
                        "/v1/messages",
                        content=raw_body,
                        headers={"Content-Type": "application/json"},
                    )
                    if upstream.status_code not in (404, 405, 501):
                        return Response(
                            content=upstream.content,
                            status_code=upstream.status_code,
                            media_type=upstream.headers.get("content-type", "application/json"),
                        )

        oai_req = anthropic_to_openai_request(body, target_model=sess.model_slug)
        display_model = requested_model or sess.model_slug

        if oai_req.get("stream"):
            orchestrator.begin_request(sess.id)
            client = orchestrator.tunnel.make_client(timeout=httpx.Timeout(300.0, connect=10.0))
            req = client.build_request("POST", "/v1/chat/completions", json=oai_req)
            try:
                upstream = await client.send(req, stream=True)
                if upstream.status_code == 400:
                    err_bytes = await upstream.aread()
                    await upstream.aclose()
                    clamped = _clamp_max_tokens_for_context_error(
                        oai_req, err_bytes, sess.context_length
                    )
                    if clamped is not None:
                        retry_req = client.build_request(
                            "POST", "/v1/chat/completions", json=clamped
                        )
                        upstream = await client.send(retry_req, stream=True)
                    else:
                        orchestrator.end_request(sess.id)
                        await client.aclose()
                        return Response(
                            content=err_bytes,
                            status_code=400,
                            media_type="application/json",
                        )
            except httpx.HTTPError as exc:
                orchestrator.end_request(sess.id)
                await client.aclose()
                return JSONResponse(
                    status_code=502,
                    content={
                        "type": "error",
                        "error": {"type": "api_error", "message": f"Tunnel error: {exc}"},
                    },
                )

            if upstream.status_code >= 400:
                err_bytes = await upstream.aread()
                orchestrator.end_request(sess.id)
                await upstream.aclose()
                await client.aclose()
                return Response(
                    content=err_bytes,
                    status_code=upstream.status_code,
                    media_type="application/json",
                )

            async def anthropic_sse_iter() -> AsyncIterator[bytes]:
                try:
                    async for chunk in openai_stream_to_anthropic_sse(
                        upstream.aiter_lines(), display_model
                    ):
                        yield chunk
                finally:
                    orchestrator.end_request(sess.id)
                    await upstream.aclose()
                    await client.aclose()

            return StreamingResponse(anthropic_sse_iter(), media_type="text/event-stream")

        try:
            async with orchestrator.track_request(sess.id):
                async with orchestrator.tunnel.make_client(
                    timeout=httpx.Timeout(300.0, connect=10.0)
                ) as client:
                    upstream = await client.post("/v1/chat/completions", json=oai_req)
                    if upstream.status_code == 400:
                        clamped = _clamp_max_tokens_for_context_error(
                            oai_req, upstream.content, sess.context_length
                        )
                        if clamped is not None:
                            upstream = await client.post("/v1/chat/completions", json=clamped)
                    if upstream.status_code >= 400:
                        return Response(
                            content=upstream.content,
                            status_code=upstream.status_code,
                            media_type="application/json",
                        )
                    oai_json = upstream.json()
                    anth_json = openai_to_anthropic_response(oai_json, display_model)
                    return JSONResponse(anth_json)
        except httpx.HTTPError as exc:
            return JSONResponse(
                status_code=502,
                content={
                    "type": "error",
                    "error": {"type": "api_error", "message": f"Tunnel error: {exc}"},
                },
            )

    @router.post("/images/generations")
    async def images_generations(request: Request) -> Response:
        if media_service is None:
            return JSONResponse(
                status_code=503,
                content={"error": {"message": "Media service unavailable", "type": "unavailable"}},
            )
        body = await request.json()
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "Missing prompt", "type": "invalid_request_error"}},
            )

        size_str = str(body.get("size") or "1024x1024")
        width, height = 1024, 1024
        if "x" in size_str:
            parts = size_str.lower().split("x", 1)
            try:
                width = max(256, min(2048, int(parts[0])))
                height = max(256, min(2048, int(parts[1])))
            except ValueError:
                width, height = 1024, 1024

        req_model = str(body.get("model") or "")
        workflow_id = _resolve_image_workflow(req_model)
        default_steps = (
            40
            if workflow_id.startswith("qwen-image-2.1-")
            else (
                24
                if workflow_id == "krea2-raw-t2i"
                else (
                    8
                    if workflow_id == "krea2-turbo-t2i"
                    else (20 if workflow_id == "flux-dev-t2i" else 4)
                )
            )
        )
        steps = int(body.get("steps") or default_steps)
        seed = int(body["seed"]) if body.get("seed") is not None else None
        response_format = str(body.get("response_format") or "b64_json")

        from ..media.service import MediaConflictError

        try:
            job = await media_service.enqueue_job(
                CreateMediaJobRequest(
                    workflow_id=workflow_id,
                    prompt=prompt,
                    negative_prompt=str(body.get("negative_prompt") or ""),
                    width=width,
                    height=height,
                    steps=steps,
                    seed=seed,
                    run_once=bool(body.get("run_once", False)),
                )
            )
        except MediaConflictError as exc:
            return JSONResponse(
                status_code=409,
                content={"error": {"message": str(exc), "type": "colabby_gpu_conflict"}},
            )
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": str(exc), "type": "invalid_request_error"}},
            )

        done = await media_service.wait_for_job(job.id)
        if done.status != MediaJobStatus.COMPLETED or not done.output_files:
            return JSONResponse(
                status_code=500,
                content={"error": {"message": done.error_message or "Generation failed"}},
            )

        base_origin = str(request.base_url).rstrip("/")
        items: list[dict[str, str]] = []
        for fname in done.output_files:
            if response_format == "url":
                items.append({"url": f"{base_origin}/api/media/files/{done.id}/{fname}"})
            else:
                raw = media_service.resolve_output_file(done.id, fname).read_bytes()
                items.append({"b64_json": base64.b64encode(raw).decode("ascii")})

        return JSONResponse({"created": int(time.time()), "data": items})

    return router
