"""Self-healing SSH tunnel manager and local mock LLM endpoint."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import json
from pathlib import Path
import shlex
import struct
import time
from typing import Any, AsyncIterator
import uuid
import zlib

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route


def _make_mock_png_bytes(width: int = 128, height: int = 128) -> bytes:
    """Encode a gradient RGB PNG using pure Python stdlib."""

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + chunk_type + data + struct.pack("!I", crc)

    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)
        for x in range(width):
            r = int((x / max(1, width - 1)) * 180) + 40
            g = int((y / max(1, height - 1)) * 140) + 50
            b = 210
            raw_rows.extend((r & 0xFF, g & 0xFF, b & 0xFF))

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    return (
        b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    )


def _make_mock_webm_bytes() -> bytes:
    """Return minimal EBML/WebM header bytes for offline 0-CU video testing."""
    return (
        b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\xf7\x81\x01\x42\xf2\x81\x04"
        b"\x42\xf3\x81\x08\x42\x82\x84webm\x42\x87\x81\x02\x42\x85\x81\x02"
        b"\x18\x53\x80\x67\xff"
    )


def control_socket_path(session_name: str) -> Path:
    """Return a short UNIX socket path (<104 bytes) for OpenSSH ControlMaster multiplexing."""
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in session_name)[:32]
    return Path(f"/tmp/cb-ssh-{safe}.sock")


class TunnelManager:
    """Supervises SSH local port-forwarding (or in-process mock LLM/ComfyUI ASGI app)."""

    def __init__(
        self,
        *,
        colab_bin: str,
        ssh_key_path: Path,
        local_port: int,
        remote_port: int,
        is_mock: bool,
    ) -> None:
        self.colab_bin = colab_bin
        self.ssh_key_path = ssh_key_path
        self.local_port = local_port
        self.remote_port = remote_port
        self.metrics_local_port = local_port + 1
        self.metrics_remote_port = 8199
        self.active_remote_port: int = remote_port
        self.health_path: str = "/v1/models"
        self.is_mock = is_mock

        self.active_session_name: str | None = None
        self.active_model_slug: str = "colabby-mock"
        self.healthy: bool = False
        self.mock_app: Starlette | None = None
        self._task: asyncio.Task[None] | None = None
        self._ssh_proc: asyncio.subprocess.Process | None = None
        self._stop_event = asyncio.Event()

    @property
    def target_base_url(self) -> str:
        """Loopback HTTP base URL exposed by the tunnel."""
        return f"http://127.0.0.1:{self.local_port}"

    def make_client(self, timeout: float | httpx.Timeout = 10.0) -> httpx.AsyncClient:
        """Return an httpx.AsyncClient routed either to the mock ASGI app or SSH loopback port."""
        if self.mock_app is not None:
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.mock_app),
                base_url="http://colabby-mock",
                timeout=timeout,
            )
        return httpx.AsyncClient(
            base_url=self.target_base_url,
            timeout=timeout,
            trust_env=False,
        )

    def make_metrics_client(self, timeout: float | httpx.Timeout = 3.0) -> httpx.AsyncClient:
        """Return an httpx.AsyncClient routed to the forwarded Colab metrics sidecar."""
        if self.mock_app is not None:
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.mock_app),
                base_url="http://colabby-mock",
                timeout=timeout,
            )
        return httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{self.metrics_local_port}",
            timeout=timeout,
            trust_env=False,
        )

    async def fetch_runtime_metrics(self, *, is_comfyui: bool = False) -> dict[str, Any] | None:
        """Query live CPU/RAM/Disk/VRAM telemetry over the existing SSH tunnel."""
        try:
            async with self.make_metrics_client(timeout=2.5) as client:
                resp = await client.get("/metrics")
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict):
                        return data
        except (httpx.HTTPError, ValueError):
            pass

        if is_comfyui:
            try:
                async with self.make_client(timeout=2.5) as client:
                    resp = await client.get("/system_stats")
                    if resp.status_code == 200:
                        raw = resp.json()
                        sys_info = raw.get("system") or {}
                        ram_total = int(sys_info.get("ram_total") or 0)
                        ram_free = int(sys_info.get("ram_free") or 0)
                        out: dict[str, Any] = {
                            "ram_used_bytes": max(0, ram_total - ram_free),
                            "ram_total_bytes": ram_total,
                        }
                        devices = raw.get("devices") or []
                        if devices and isinstance(devices[0], dict):
                            dev = devices[0]
                            vram_total = int(dev.get("vram_total") or 0)
                            vram_free = int(dev.get("vram_free") or 0)
                            out["gpu_name"] = str(dev.get("name") or "")
                            out["vram_used_bytes"] = max(0, vram_total - vram_free)
                            out["vram_total_bytes"] = vram_total
                        return out
            except (httpx.HTTPError, ValueError):
                pass
        return None

    async def probe_health(self) -> bool:
        """Check whether `self.health_path` on the active tunnel responds 200 OK."""
        try:
            async with self.make_client(timeout=2.0) as client:
                resp = await client.get(self.health_path)
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def probe_models(self) -> bool:
        """Backward-compatible health probe alias."""
        return await self.probe_health()

    async def start(
        self,
        session_name: str,
        model_slug: str,
        *,
        remote_port: int | None = None,
        health_path: str = "/v1/models",
        wait_timeout: float = 30.0,
    ) -> bool:
        """Start supervising the tunnel for `session_name` and wait for health."""
        await self.stop()
        self.active_session_name = session_name
        self.active_model_slug = model_slug
        self.active_remote_port = remote_port or self.remote_port
        self.health_path = health_path
        self.healthy = False
        self._stop_event = asyncio.Event()

        if self.is_mock:
            self.mock_app = self._build_mock_app()
            self.healthy = await self.probe_health()
            return self.healthy

        self._task = asyncio.create_task(self._run_ssh_loop(session_name))
        deadline = time.monotonic() + wait_timeout
        while time.monotonic() < deadline:
            if await self.probe_health():
                self.healthy = True
                return True
            await asyncio.sleep(0.2)
        return False

    async def stop(self) -> None:
        """Terminate active tunnel subprocess or clear mock ASGI app."""
        prev_session = self.active_session_name
        self._stop_event.set()
        self.healthy = False
        self.active_session_name = None
        self.mock_app = None

        if prev_session and not self.is_mock:
            sock_path = control_socket_path(prev_session)
            if sock_path.exists():
                with suppress(Exception):
                    exit_proc = await asyncio.create_subprocess_exec(
                        "ssh",
                        "-O",
                        "exit",
                        "-S",
                        str(sock_path),
                        "root@colab",
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                    await asyncio.wait_for(exit_proc.wait(), timeout=2.0)

        if self._ssh_proc is not None and self._ssh_proc.returncode is None:
            with suppress(ProcessLookupError):
                self._ssh_proc.terminate()
            try:
                await asyncio.wait_for(self._ssh_proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                with suppress(ProcessLookupError):
                    self._ssh_proc.kill()
        self._ssh_proc = None

        if prev_session and not self.is_mock:
            with suppress(OSError):
                control_socket_path(prev_session).unlink(missing_ok=True)

        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        self._task = None

    async def _run_ssh_loop(self, session_name: str) -> None:
        """Keep `ssh -N -L` alive with ControlMaster multiplexing and automatic 3s reconnect."""
        sock_path = control_socket_path(session_name)
        while not self._stop_event.is_set():
            with suppress(OSError):
                sock_path.unlink(missing_ok=True)
            proxy_cmd = (
                f"{shlex.quote(self.colab_bin)} ssh --proxy-mode "
                f"-s {shlex.quote(session_name)} -i {shlex.quote(str(self.ssh_key_path))}"
            )
            self._ssh_proc = await asyncio.create_subprocess_exec(
                "ssh",
                "-N",
                "-L",
                f"127.0.0.1:{self.local_port}:127.0.0.1:{self.active_remote_port}",
                "-L",
                f"127.0.0.1:{self.metrics_local_port}:127.0.0.1:{self.metrics_remote_port}",
                "-i",
                str(self.ssh_key_path),
                "-o",
                f"ProxyCommand={proxy_cmd}",
                "-o",
                "ControlMaster=auto",
                "-o",
                f"ControlPath={sock_path}",
                "-o",
                "ControlPersist=30",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "UserKnownHostsFile=/dev/null",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=4",
                "-o",
                "ConnectTimeout=25",
                "root@colab",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )

            while not self._stop_event.is_set() and self._ssh_proc.returncode is None:
                self.healthy = await self.probe_health()
                await asyncio.sleep(1.5)

            self.healthy = False
            if self._ssh_proc.returncode is None:
                with suppress(ProcessLookupError):
                    self._ssh_proc.terminate()
                with suppress(Exception):
                    await self._ssh_proc.wait()
            if not self._stop_event.is_set():
                await asyncio.sleep(3.0)

    def _build_mock_app(self) -> Starlette:
        """Build an in-process OpenAI + Anthropic ASGI app for zero-CU mock testing."""
        manager = self

        async def handle_models(_request: Request) -> JSONResponse:
            return JSONResponse(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": manager.active_model_slug,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "colabby-mock",
                        }
                    ],
                }
            )

        async def handle_chat(request: Request) -> Any:
            body = await request.json()
            messages = body.get("messages") or []
            last_msg = ""
            if messages and isinstance(messages[-1], dict):
                content = messages[-1].get("content", "")
                last_msg = content if isinstance(content, str) else json.dumps(content)
            reply_text = (
                f"[Colabby Mock: {manager.active_model_slug}] "
                f"Received prompt ({len(last_msg)} chars). Ready for real GPU when GPU_REAL_ENABLED=1."
            )
            if body.get("stream"):

                async def event_gen() -> AsyncIterator[str]:
                    chunk = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": manager.active_model_slug,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": reply_text},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    done_chunk = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": manager.active_model_slug,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(done_chunk)}\n\n"
                    yield "data: [DONE]\n\n"

                return StreamingResponse(event_gen(), media_type="text/event-stream")

            return JSONResponse(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": manager.active_model_slug,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply_text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 18, "total_tokens": 30},
                }
            )

        async def handle_anthropic_messages(request: Request) -> JSONResponse:
            body = await request.json()
            return JSONResponse(
                {
                    "id": "msg_mock",
                    "type": "message",
                    "role": "assistant",
                    "model": body.get("model") or manager.active_model_slug,
                    "content": [
                        {
                            "type": "text",
                            "text": f"[Colabby Mock Anthropic: {manager.active_model_slug}] OK.",
                        }
                    ],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 10, "output_tokens": 12},
                }
            )

        mock_inputs: dict[str, bytes] = {}
        mock_outputs: dict[str, tuple[bytes, str]] = {}
        mock_history: dict[str, dict[str, Any]] = {}

        async def handle_system_stats(_request: Request) -> JSONResponse:
            return JSONResponse(
                {
                    "system": {"os": "posix", "comfyui_version": "colabby-mock"},
                    "devices": [
                        {"name": "Colabby Mock GPU", "type": "cuda", "vram_total": 24 << 30}
                    ],
                }
            )

        async def handle_upload_image(request: Request) -> JSONResponse:
            form = await request.form()
            upload = form.get("image")
            filename = getattr(upload, "filename", None) or f"input_{uuid.uuid4().hex[:6]}.png"
            data = (
                await upload.read() if (upload is not None and not isinstance(upload, str)) else b""
            )
            safe_name = Path(str(filename)).name
            mock_inputs[safe_name] = data
            return JSONResponse({"name": safe_name, "subfolder": "", "type": "input"})

        async def handle_prompt(request: Request) -> JSONResponse:
            body = await request.json()
            graph = body.get("prompt") or {}
            graph_text = json.dumps(graph)
            is_video = any(
                marker in graph_text
                for marker in (
                    "SaveWEBM",
                    "SaveVideo",
                    "VHS_VideoCombine",
                    "LTXV",
                    "WanImageToVideo",
                )
            )
            prompt_id = uuid.uuid4().hex[:12]
            if is_video:
                out_name = f"colabby_{prompt_id}.webm"
                mock_outputs[out_name] = (_make_mock_webm_bytes(), "video/webm")
                outputs = {
                    "99": {
                        "videos": [{"filename": out_name, "subfolder": "", "type": "output"}],
                    }
                }
            else:
                out_name = f"colabby_{prompt_id}.png"
                mock_outputs[out_name] = (_make_mock_png_bytes(), "image/png")
                outputs = {
                    "9": {
                        "images": [{"filename": out_name, "subfolder": "", "type": "output"}],
                    }
                }
            mock_history[prompt_id] = {
                "prompt": [1, prompt_id, graph, {}, []],
                "outputs": outputs,
                "status": {"status_str": "success", "completed": True, "messages": []},
            }
            return JSONResponse({"prompt_id": prompt_id, "number": 1, "node_errors": {}})

        async def handle_queue(_request: Request) -> JSONResponse:
            return JSONResponse({"queue_running": [], "queue_pending": []})

        async def handle_history(request: Request) -> JSONResponse:
            prompt_id = str(request.path_params["prompt_id"])
            entry = mock_history.get(prompt_id)
            return JSONResponse({prompt_id: entry} if entry else {})

        async def handle_view(request: Request) -> Any:
            from starlette.responses import Response

            filename = Path(str(request.query_params.get("filename") or "")).name
            item = mock_outputs.get(filename)
            if item is None:
                return JSONResponse({"error": "not found"}, status_code=404)
            content, media_type = item
            return Response(content=content, media_type=media_type)

        async def handle_interrupt(_request: Request) -> JSONResponse:
            return JSONResponse({"ok": True})

        async def handle_metrics(_request: Request) -> JSONResponse:
            return JSONResponse(
                {
                    "cpu_pct": 18.4,
                    "cpu_cores": 8,
                    "ram_used_bytes": int(6.4 * (1024**3)),
                    "ram_total_bytes": int(53.0 * (1024**3)),
                    "disk_used_bytes": int(34.2 * (1024**3)),
                    "disk_total_bytes": int(235.7 * (1024**3)),
                    "gpu_name": "Colabby Mock L4",
                    "gpu_util_pct": 42.0,
                    "gpu_temp_c": 51,
                    "vram_used_bytes": int(14.8 * (1024**3)),
                    "vram_total_bytes": int(24.0 * (1024**3)),
                }
            )

        return Starlette(
            routes=[
                Route("/v1/models", handle_models, methods=["GET"]),
                Route("/v1/chat/completions", handle_chat, methods=["POST"]),
                Route("/v1/messages", handle_anthropic_messages, methods=["POST"]),
                Route("/system_stats", handle_system_stats, methods=["GET"]),
                Route("/upload/image", handle_upload_image, methods=["POST"]),
                Route("/prompt", handle_prompt, methods=["POST"]),
                Route("/queue", handle_queue, methods=["GET"]),
                Route("/history/{prompt_id}", handle_history, methods=["GET"]),
                Route("/view", handle_view, methods=["GET"]),
                Route("/interrupt", handle_interrupt, methods=["POST"]),
                Route("/metrics", handle_metrics, methods=["GET"]),
            ]
        )
