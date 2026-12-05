"""Tests for Colab GPU best-practice improvements (backoff, 412, safety guard, aria2c, fallback, preview)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from colabby.colab.cli_provider import (
    TIER_EST_RATE,
    ColabCliProvider,
    classify_allocation_error,
)
from colabby.colab.mock_provider import MockColabProvider
from colabby.colab.provider import ColabAllocationError
from colabby.colab.tunnel import TunnelManager
from colabby.config import Settings
from colabby.db import Database
from colabby.drive.vault import DriveVault
from colabby.engines.download_helper import build_aria2_hf_download_block
from colabby.media.workflows import compile_comfyui_prompt, get_workflow_preset
from colabby.orchestrator import SessionOrchestrator
from colabby.safety_guard import SessionSafetyGuard
from colabby.schemas import (
    CreateMediaJobRequest,
    GpuTier,
    SessionStatus,
    StartSessionRequest,
)


def test_classify_http_412_is_hard_stop() -> None:
    err = classify_allocation_error(1, "HTTP 412: duplicate GPU tier assignment")
    assert err is not None
    assert err.retryable is False
    assert err.reason == "HARD_STOP"


def test_cli_create_session_sets_fast_backoff_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider = ColabCliProvider("colab", tmp_path / "id_ed25519")
    captured_env: dict[str, str] = {}

    monkeypatch.setattr(provider, "ensure_ssh_key", lambda: tmp_path / "id_ed25519")

    async def fake_run_cli(
        args: list[str], *, extra_env: dict[str, str] | None = None
    ) -> tuple[int, str]:
        del args
        if extra_env:
            captured_env.update(extra_env)
        return 0, "Session created"

    monkeypatch.setattr(provider, "_run_cli", fake_run_cli)
    info = asyncio.run(provider.create_session("colabby-test", GpuTier.L4))
    assert info.gpu_tier == GpuTier.L4
    assert captured_env["COLAB_CLI_ASSIGN_RETRIES"] == "0"
    assert captured_env["COLAB_CLI_RETRY_BACKOFF"] == "1"


def test_safety_guard_arms_and_disarms_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    guard = SessionSafetyGuard(colab_bin="/usr/local/bin/colab", enabled=True)
    cmd = guard.build_deadline_command("colabby-abc", 3600)
    assert cmd[:3] == ["nohup", "sh", "-c"]
    assert "sleep 3600" in cmd[3]
    assert "/usr/local/bin/colab stop -s colabby-abc" in cmd[3]

    popen_calls: list[list[str]] = []
    killed_pgids: list[int] = []

    def fake_popen(args: list[str], **kwargs: Any) -> MagicMock:
        del kwargs
        popen_calls.append(args)
        proc = MagicMock()
        proc.pid = 42424 + len(popen_calls)
        proc.poll.return_value = None
        return proc

    monkeypatch.setattr("colabby.safety_guard.subprocess.Popen", fake_popen)
    monkeypatch.setattr("colabby.safety_guard.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("colabby.safety_guard.sys.platform", "darwin")
    monkeypatch.setattr("colabby.safety_guard.os.killpg", lambda pid, sig: killed_pgids.append(pid))

    pid = guard.arm_session("sess1", "colabby-s1", max_duration_min=30)
    assert pid is not None
    assert any("caffeinate" in call[0] for call in popen_calls)
    assert any(call[0] == "nohup" for call in popen_calls)

    guard.disarm_session("sess1")
    assert pid in killed_pgids


def test_aria2_download_block_fixes_output_name_and_has_fallback() -> None:
    block = build_aria2_hf_download_block(
        "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        "/content/models/wan21",
        ["split_files/vae/wan_2.1_vae.safetensors"],
    )
    assert "aria2c -x 16 -s 16" in block
    assert "-o wan_2.1_vae.safetensors" in block
    assert "Authorization: Bearer ${HF_TOKEN}" in block
    assert "HF_HUB_DISABLE_PROGRESS_BARS=1" in block


def test_orchestrator_fallback_gpu_and_live_cu_rate(tmp_path: Path) -> None:
    settings = Settings(
        colabby_data_dir=str(tmp_path),
        gpu_real_enabled=False,
        tunnel_local_port=18333,
    )
    db = Database(settings.db_path)
    db.seed_catalog(Path(__file__).resolve().parent.parent / "catalog" / "models.yaml")

    provider = MockColabProvider()
    original_create = provider.create_session
    seen_tiers: list[GpuTier] = []

    async def flaky_create(session_name: str, gpu_tier: GpuTier) -> Any:
        seen_tiers.append(gpu_tier)
        if gpu_tier == GpuTier.A100:
            raise ColabAllocationError(
                "503 Service Unavailable", retryable=True, reason="CAPACITY_UNAVAILABLE"
            )
        return await original_create(session_name, gpu_tier)

    provider.create_session = flaky_create  # type: ignore[method-assign]

    tunnel = TunnelManager(
        colab_bin=settings.colab_bin,
        ssh_key_path=tmp_path / "id_ed25519",
        local_port=settings.tunnel_local_port,
        remote_port=settings.remote_llm_port,
        is_mock=True,
    )
    vault = DriveVault(
        db=db,
        rclone_bin="rclone",
        remote="gdrive",
        root_folder="colabby",
        gpu_real_enabled=False,
    )
    orch = SessionOrchestrator(
        settings=settings,
        db=db,
        provider=provider,
        tunnel=tunnel,
        vault=vault,
        capacity_backoff_sec=[0],
        max_capacity_attempts=4,
    )

    async def _run() -> None:
        rec = await orch.start_llm_session(
            StartSessionRequest(
                model_slug="qwen3-32b-q4km",
                gpu_tier=GpuTier.A100,
                fallback_gpu_tiers=[GpuTier.L4],
            )
        )
        for _ in range(100):
            cur = db.get_session(rec.id)
            if cur and cur.status in (SessionStatus.RUNNING, SessionStatus.FAILED):
                break
            await asyncio.sleep(0.05)

        final = db.get_session(rec.id)
        assert final is not None
        assert final.status == SessionStatus.RUNNING
        assert final.gpu_tier == GpuTier.L4
        assert seen_tiers == [GpuTier.A100, GpuTier.A100, GpuTier.L4]
        assert final.cu_rate_hourly > 0
        assert final.cu_rate_hourly != TIER_EST_RATE[GpuTier.A100]
        await orch.stop_session(rec.id, reason="Test cleanup")

    asyncio.run(_run())


def test_video_preview_mode_clamps_frames_and_steps() -> None:
    ltx_preset = get_workflow_preset("ltx-video-t2v")
    assert ltx_preset is not None
    req = CreateMediaJobRequest(
        workflow_id="ltx-video-t2v",
        prompt="a drone shot over mountains",
        frames=49,
        steps=25,
        preview_mode=True,
    )
    graph = compile_comfyui_prompt(ltx_preset, req, seed=12345)
    assert graph["7"]["inputs"]["length"] == 17
    assert graph["8"]["inputs"]["steps"] == 12

    wan_preset = get_workflow_preset("wan21-t2v-1.3b")
    assert wan_preset is not None
    wan_req = CreateMediaJobRequest(
        workflow_id="wan21-t2v-1.3b",
        prompt="ocean waves at sunset",
        frames=65,
        steps=30,
        preview_mode=True,
    )
    wan_graph = compile_comfyui_prompt(wan_preset, wan_req, seed=99)
    assert wan_graph["6"]["inputs"]["length"] == 17
    assert wan_graph["7"]["inputs"]["steps"] == 12
