"""End-to-end tests for orchestrator, mock tunnel, gateway proxy, watchdog, and Drive prep."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import socket

from fastapi.testclient import TestClient

from colabby.colab.mock_provider import MockColabProvider
from colabby.config import Settings
from colabby.main import create_app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_settings(tmp_path: Path) -> Settings:
    catalog = Path(__file__).resolve().parent.parent / "catalog" / "models.yaml"
    return Settings(
        colabby_data_dir=str(tmp_path / "data"),
        gpu_real_enabled=False,
        tunnel_local_port=_free_port(),
        catalog_path=str(catalog),
        colabby_dsh_home=str(tmp_path / "dsh"),
        web_dist_dir=str(tmp_path / "no-dist"),
    )


def test_full_mock_llm_lifecycle_gateway_and_kill_all(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    provider = MockColabProvider(step_delay_sec=0.01)
    app = create_app(cfg, provider_override=provider, watchdog_poll_sec=60.0)

    with TestClient(app) as client:
        # Offline gateway returns 503 cleanly
        offline = client.post(
            "/v1/chat/completions",
            json={
                "model": "glm-5.3-flash-2.51bpw",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert offline.status_code == 503

        # Start LLM session
        start_resp = client.post(
            "/api/sessions/start",
            json={
                "model_slug": "glm-5.3-flash-2.51bpw",
                "lifecycle_mode": "idle_auto_stop",
                "idle_timeout_min": 20,
            },
        )
        assert start_resp.status_code == 200
        sid = start_resp.json()["session"]["id"]

        # Wait briefly for mock allocation + remote script + tunnel startup
        for _ in range(50):
            st = client.get(f"/api/sessions/{sid}").json()["session"]
            if st["status"] == "running":
                break
            import time

            time.sleep(0.05)
        else:
            raise AssertionError(f"Session never reached running: {st}")

        # Single-active-GPU guard blocks second concurrent LLM
        dup = client.post("/api/sessions/start", json={"model_slug": "qwen3-32b-q4km"})
        assert dup.status_code == 400

        # Proxy /v1/models, /v1/chat/completions, and /v1/messages
        models_res = client.get("/v1/models")
        assert models_res.status_code == 200
        assert models_res.json()["data"][0]["id"] == "glm-5.3-flash-2.51bpw"

        chat_res = client.post(
            "/v1/chat/completions",
            json={
                "model": "glm-5.3-flash-2.51bpw",
                "messages": [{"role": "user", "content": "ping"}],
            },
        )
        assert chat_res.status_code == 200
        assert "Colabby Mock" in chat_res.json()["choices"][0]["message"]["content"]

        anth_res = client.post(
            "/v1/messages",
            json={
                "model": "glm-5.3-flash-2.51bpw",
                "messages": [{"role": "user", "content": "ping"}],
            },
        )
        assert anth_res.status_code == 200
        assert "Mock Anthropic" in anth_res.json()["content"][0]["text"]

        # Activity count incremented twice
        sess_after = client.get(f"/api/sessions/{sid}").json()["session"]
        assert sess_after["request_count"] == 2

        # Live runtime metrics endpoint returns mock CPU/RAM/Disk/VRAM telemetry
        metrics_res = client.get("/api/system/runtime-metrics")
        assert metrics_res.status_code == 200
        metrics_body = metrics_res.json()
        assert metrics_body["available"] is True
        assert metrics_body["metrics"]["ram_total_bytes"] > 0
        assert metrics_body["metrics"]["vram_total_bytes"] > 0
        assert metrics_body["metrics"]["disk_total_bytes"] > 0

        # Toggle to keep_running
        patch_res = client.patch(
            f"/api/sessions/{sid}/lifecycle",
            json={"lifecycle_mode": "keep_running", "cu_budget_cap": 40.0},
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["session"]["lifecycle_mode"] == "keep_running"

        # Kill switch stops all sessions and drops burn rate to 0.00 CU/hr
        kill_res = client.post("/api/sessions/kill-all")
        assert kill_res.status_code == 200
        assert kill_res.json()["remaining_colab_sessions"] == 0
        assert kill_res.json()["cu_rate_hourly"] == 0.0


def test_watchdog_idle_auto_stop_and_cpu_prep(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    provider = MockColabProvider(step_delay_sec=0.01)
    app = create_app(cfg, provider_override=provider, watchdog_poll_sec=60.0)

    with TestClient(app) as client:
        # Run CPU prep job to cache a model to Drive Vault
        prep_res = client.post("/api/drive/prep/qwen3-32b-q4km")
        assert prep_res.status_code == 200
        prep_id = prep_res.json()["session"]["id"]

        for _ in range(50):
            ps = client.get(f"/api/sessions/{prep_id}").json()["session"]
            if ps["status"] == "stopped":
                break
            import time

            time.sleep(0.05)
        else:
            raise AssertionError(f"Prep job did not finish: {ps}")

        drive_res = client.get("/api/drive/status").json()
        assert any(
            a["slug"] == "qwen3-32b-q4km" and a["status"] == "cached"
            for a in drive_res["artifacts"]
        )

        # Start LLM session and simulate idle expiry
        start_res = client.post(
            "/api/sessions/start",
            json={
                "model_slug": "qwen3-32b-q4km",
                "lifecycle_mode": "idle_auto_stop",
                "idle_timeout_min": 10,
            },
        )
        sid = start_res.json()["session"]["id"]
        for _ in range(50):
            st = client.get(f"/api/sessions/{sid}").json()["session"]
            if st["status"] == "running":
                break
            import time

            time.sleep(0.05)

        ctx = app.state.ctx
        stale_ts = (datetime.now(timezone.utc) - timedelta(minutes=15)).isoformat()
        ctx.db.update_session(sid, last_activity_at=stale_ts)

        stopped_ids = asyncio.run(ctx.watchdog.run_once())
        assert sid in stopped_ids
        final_sess = client.get(f"/api/sessions/{sid}").json()["session"]
        assert final_sess["status"] == "stopped"
        assert "Idle auto-stop" in final_sess["status_detail"]
