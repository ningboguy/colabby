"""Tests for gateway Anthropic translation, auto-boot, auth, Watchdog recovery, Drive sync, and LoRA namespacing."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import socket
import time
from typing import AsyncIterator

from fastapi.testclient import TestClient

from colabby.colab.mock_provider import MockColabProvider
from colabby.colab.tunnel import control_socket_path
from colabby.config import Settings
from colabby.db import Database, utc_now_iso
from colabby.drive.prep_worker import PrepWorker
from colabby.drive.vault import DriveVault
from colabby.engines.base import get_engine_runner
from colabby.gateway.anthropic_compat import (
    anthropic_to_openai_request,
    openai_stream_to_anthropic_sse,
    openai_to_anthropic_response,
)
from colabby.main import create_app
from colabby.schemas import (
    CreateMediaJobRequest,
    EngineType,
    GpuTier,
    LifecycleMode,
    MediaJobRecord,
    MediaJobStatus,
    MediaKind,
    ModelRecord,
    SessionKind,
    SessionRecord,
    SessionStatus,
    StoragePolicy,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    catalog = Path(__file__).resolve().parent.parent / "catalog" / "models.yaml"
    base: dict[str, object] = {
        "colabby_data_dir": str(tmp_path / "data"),
        "gpu_real_enabled": False,
        "tunnel_local_port": _free_port(),
        "catalog_path": str(catalog),
        "colabby_dsh_home": str(tmp_path / "dsh"),
        "web_dist_dir": str(tmp_path / "no-dist"),
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def test_settings_defaults_auth_middleware_and_spa_traversal(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html>colabby-spa</html>", encoding="utf-8")
    secret_outside = tmp_path / "secret.txt"
    secret_outside.write_text("TOP_SECRET", encoding="utf-8")

    cfg = _make_settings(
        tmp_path,
        colabby_api_key="sk-test-secret",
        colabby_require_auth=True,
        default_idle_timeout_min=42,
        default_max_duration_min=240,
        default_cu_budget_cap=12.5,
        web_dist_dir=str(dist_dir),
    )
    app = create_app(cfg, provider_override=MockColabProvider(step_delay_sec=0.01))

    with TestClient(app) as client:
        # Health remains public even when auth is enforced
        assert client.get("/api/health").status_code == 200

        # Unauthenticated API & gateway calls are rejected with 401
        assert client.get("/api/system/status").status_code == 401
        assert client.get("/v1/models").status_code == 401

        # Valid Bearer or x-api-key succeeds and exposes configured defaults
        headers = {"Authorization": "Bearer sk-test-secret"}
        st_resp = client.get("/api/system/status", headers=headers)
        assert st_resp.status_code == 200
        st_json = st_resp.json()
        assert st_json["auth_enforced"] is True
        assert st_json["defaults"] == {
            "idle_timeout_min": 42,
            "max_duration_min": 240,
            "cu_budget_cap": 12.5,
        }

        # Starting a session without explicit caps inherits Settings defaults
        start = client.post(
            "/api/sessions/start",
            headers={"x-api-key": "sk-test-secret"},
            json={"model_slug": "qwen3-32b-q4km"},
        )
        assert start.status_code == 200
        sess = start.json()["session"]
        assert sess["idle_timeout_min"] == 42
        assert sess["max_duration_min"] == 240
        assert sess["cu_budget_cap"] == 12.5

        # active_prep_sessions only lists PREP sessions, never the LLM session
        live_status = client.get("/api/system/status", headers=headers).json()
        assert live_status["active_prep_sessions"] == []

        # SPA fallback serves index.html and blocks path traversal outside dist/
        spa = client.get("/dashboard")
        assert spa.status_code == 200
        assert "colabby-spa" in spa.text
        trav = client.get("/..%2Fsecret.txt")
        assert "TOP_SECRET" not in trav.text


def test_drive_vault_single_pass_lsjson_and_pruning(tmp_path: Path, monkeypatch: object) -> None:
    db = Database(tmp_path / "colabby.db")
    db.upsert_drive_artifact(
        slug="stale-deleted-model",
        kind="model",
        remote_path="gdrive:Colabby/models/stale-deleted-model",
        size_bytes=999,
        status="cached",
    )
    vault = DriveVault(
        db=db,
        rclone_bin="rclone",
        remote="gdrive",
        root_folder="Colabby",
        gpu_real_enabled=True,
    )

    calls: list[tuple[str, ...]] = []

    async def fake_run_rclone(*args: str) -> tuple[int, str, str]:
        calls.append(args)
        payload = [
            {"Path": "models/qwen3-32b-q4km/part1.gguf", "Size": 1000},
            {"Path": "models/qwen3-32b-q4km/part2.gguf", "Size": 2500},
            {"Path": "bins/llamacpp/llama-server", "Size": 500},
        ]
        return 0, json.dumps(payload), ""

    monkeypatch.setattr(vault, "is_rclone_available", lambda: True)  # type: ignore[attr-defined]
    monkeypatch.setattr(vault, "_run_rclone", fake_run_rclone)  # type: ignore[attr-defined]

    artifacts = asyncio.run(vault.refresh_artifacts(force=True))
    assert len(calls) == 1
    assert calls[0] == ("lsjson", "gdrive:Colabby", "-R", "--files-only")

    by_slug = {a.slug: a for a in artifacts}
    assert "stale-deleted-model" not in by_slug
    assert by_slug["qwen3-32b-q4km"].size_bytes == 3500
    assert by_slug["llamacpp"].kind == "bin"
    assert by_slug["llamacpp"].size_bytes == 500


def test_hf_token_propagation_and_lora_repo_namespacing(tmp_path: Path) -> None:
    db = Database(tmp_path / "colabby.db")
    vault = DriveVault(
        db=db,
        rclone_bin="rclone",
        remote="gdrive",
        root_folder="Colabby",
        gpu_real_enabled=False,
    )
    prep = PrepWorker(vault, hf_token="hf_secret_123")
    model = ModelRecord(
        slug="flux1-dev-fp8",
        name="FLUX.1-dev",
        hf_repo="Comfy-Org/flux1-dev",
        engine=EngineType.COMFYUI,
        recommended_gpu=GpuTier.L4,
    )
    prep_script = prep.build_prep_script(model)
    assert "export HF_TOKEN=hf_secret_123" in prep_script

    comfy_script = get_engine_runner(EngineType.COMFYUI).build_launch_script(
        model=model,
        context_length=4096,
        remote_port=8188,
        use_drive_cache=False,
        save_to_drive=False,
        drive_helpers_sh="",
        hf_token="hf_secret_123",
    )
    assert "export HF_TOKEN=hf_secret_123" in comfy_script

    # Verify LoRA filenames from different repos with identical basenames never collide
    cfg = _make_settings(tmp_path, hf_token="hf_secret_123")
    app = create_app(cfg, provider_override=MockColabProvider(step_delay_sec=0.01))
    ctx = app.state.ctx
    dummy_sess = SessionRecord(
        id="s1",
        colab_session_name="colabby-s1",
        kind=SessionKind.MEDIA,
        model_slug="krea2-raw-fp8",
        engine=EngineType.COMFYUI,
        gpu_tier=GpuTier.L4,
        created_at=utc_now_iso(),
    )
    dummy_job = MediaJobRecord(
        id="j1",
        workflow_id="krea2-raw-t2i",
        kind=MediaKind.IMAGE,
        model_slug="krea2-raw-fp8",
        gpu_tier=GpuTier.L4,
        created_at=utc_now_iso(),
    )
    lora_a = asyncio.run(
        ctx.media._ensure_lora_on_runtime(
            dummy_job,
            dummy_sess,
            CreateMediaJobRequest(
                lora_repo="authorA/style-one", lora_filename="pytorch_lora_weights.safetensors"
            ),
        )
    )
    lora_b = asyncio.run(
        ctx.media._ensure_lora_on_runtime(
            dummy_job,
            dummy_sess,
            CreateMediaJobRequest(
                lora_repo="authorB/style-two", lora_filename="pytorch_lora_weights.safetensors"
            ),
        )
    )
    assert lora_a != lora_b
    assert lora_a == "authorA__style-one__pytorch_lora_weights.safetensors"
    assert lora_b == "authorB__style-two__pytorch_lora_weights.safetensors"
    assert len(str(control_socket_path("colabby-abcdef"))) < 80


def test_watchdog_orphan_reconciliation_and_in_flight_idle_guard(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    provider = MockColabProvider(step_delay_sec=0.01)

    # Pre-populate DB with a crashed LOADING session and provider with an untracked colabby-* VM
    db = Database(cfg.db_path)
    stale_loading = SessionRecord(
        id="crashed123",
        colab_session_name="colabby-crashe",
        kind=SessionKind.LLM,
        model_slug="qwen3-32b-q4km",
        engine=EngineType.LLAMACPP,
        gpu_tier=GpuTier.L4,
        status=SessionStatus.LOADING,
        created_at=utc_now_iso(),
    )
    db.create_session(stale_loading)
    asyncio.run(provider.create_session("colabby-crashe", GpuTier.L4))
    asyncio.run(provider.create_session("colabby-orphan", GpuTier.G4))

    app = create_app(cfg, provider_override=provider, watchdog_poll_sec=60.0)
    with TestClient(app) as client:
        # Lifespan startup reconciliation must clean up both crashed DB row and orphan Colab VM
        rec = client.get("/api/sessions/crashed123").json()["session"]
        assert rec["status"] == "failed"
        assert asyncio.run(provider.list_sessions()) == []

        # Start a healthy session and verify in-flight requests block idle auto-stop
        s_resp = client.post(
            "/api/sessions/start",
            json={
                "model_slug": "qwen3-32b-q4km",
                "lifecycle_mode": "idle_auto_stop",
                "idle_timeout_min": 5,
            },
        )
        sid = s_resp.json()["session"]["id"]
        for _ in range(50):
            if client.get(f"/api/sessions/{sid}").json()["session"]["status"] == "running":
                break
            time.sleep(0.05)

        ctx = app.state.ctx
        expired_ts = (datetime.now(timezone.utc) - timedelta(minutes=20)).isoformat()
        ctx.db.update_session(sid, last_activity_at=expired_ts)

        # While request is in flight, Watchdog must NOT stop the session
        ctx.orchestrator.begin_request(sid)
        ctx.db.update_session(sid, last_activity_at=expired_ts)
        assert asyncio.run(ctx.watchdog.run_once()) == []
        assert client.get(f"/api/sessions/{sid}").json()["session"]["status"] == "running"

        # Completing the request refreshes last_activity_at; if expired again, Watchdog stops it
        ctx.orchestrator.end_request(sid)
        ctx.db.update_session(sid, last_activity_at=expired_ts)
        stopped = asyncio.run(ctx.watchdog.run_once())
        assert sid in stopped


def test_anthropic_compat_and_scale_from_zero_autostart(tmp_path: Path) -> None:
    # 1. Unit test Anthropic <-> OpenAI request/response/SSE translation with tools
    anth_body = {
        "model": "claude-sonnet-4-5",
        "system": [{"type": "text", "text": "Be concise."}],
        "max_tokens": 256,
        "tools": [
            {
                "name": "get_weather",
                "description": "Fetch weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            }
        ],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Weather in Tokyo?"}]}],
    }
    oai_req = anthropic_to_openai_request(anth_body, target_model="qwen3-32b-q4km")
    assert oai_req["model"] == "qwen3-32b-q4km"
    assert oai_req["messages"][0] == {"role": "system", "content": "Be concise."}
    assert oai_req["tools"][0]["function"]["name"] == "get_weather"

    oai_tool_resp = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Checking Tokyo.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 15},
    }
    anth_resp = openai_to_anthropic_response(oai_tool_resp, "claude-sonnet-4-5")
    assert anth_resp["stop_reason"] == "tool_use"
    assert anth_resp["content"][0] == {"type": "text", "text": "Checking Tokyo."}
    assert anth_resp["content"][1]["type"] == "tool_use"
    assert anth_resp["content"][1]["input"] == {"city": "Tokyo"}

    async def _collect_sse() -> str:
        async def _fake_lines() -> AsyncIterator[str]:
            yield 'data: {"choices":[{"delta":{"content":"Hello "},"finish_reason":null}]}'
            yield 'data: {"choices":[{"delta":{"content":"Claude!"},"finish_reason":"stop"}]}'
            yield "data: [DONE]"

        chunks = [
            c.decode("utf-8")
            async for c in openai_stream_to_anthropic_sse(_fake_lines(), "claude-sonnet")
        ]
        return "".join(chunks)

    sse_out = asyncio.run(_collect_sse())
    assert "event: message_start" in sse_out
    assert '"text_delta"' in sse_out
    assert "Hello " in sse_out and "Claude!" in sse_out
    assert "event: message_stop" in sse_out

    # 2. Integration test: Scale-from-Zero auto-boot + translated /v1/messages + absolute image URL
    cfg = _make_settings(tmp_path)
    app = create_app(cfg, provider_override=MockColabProvider(step_delay_sec=0.01))
    with TestClient(app) as client:
        # Enable Auto-Boot via PATCH /api/system/settings
        patch = client.patch("/api/system/settings", json={"auto_start_on_request": True})
        assert patch.status_code == 200
        assert patch.json()["auto_start_on_request"] is True

        # While GPU is still asleep, /v1/models lists cataloged LLMs
        models_idle = client.get("/v1/models").json()
        assert len(models_idle["data"]) >= 3

        # Calling /v1/messages with x-colabby-translate-anthropic=1 auto-boots GPU and translates!
        msg_res = client.post(
            "/v1/messages",
            headers={"x-colabby-translate-anthropic": "1"},
            json={
                "model": "qwen3-32b-q4km",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "Wake up!"}],
            },
        )
        assert msg_res.status_code == 200
        msg_json = msg_res.json()
        assert msg_json["type"] == "message"
        assert "Colabby Mock: qwen3-32b-q4km" in msg_json["content"][0]["text"]

        # Stop LLM so we can test /v1/images/generations with Krea-2 + response_format="url"
        client.post("/api/sessions/kill-all")
        img_res = client.post(
            "/v1/images/generations",
            json={
                "model": "krea2-turbo-fp8",
                "prompt": "sunlit courtyard",
                "response_format": "url",
                "run_once": True,
            },
        )
        assert img_res.status_code == 200
        img_url = img_res.json()["data"][0]["url"]
        assert img_url.startswith("http://testserver/api/media/files/")
