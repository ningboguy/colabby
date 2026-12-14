"""Tests for google-colab-cli command generation, error classification, and output parsing."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
import subprocess
import sys

import pytest

from colabby.colab.cli_provider import (
    _REMOTE_LOG_FOLLOWER_PY,
    ColabCliProvider,
    build_new_session_args,
    build_remote_job_attach_wrapper,
    build_remote_job_launch_wrapper,
    classify_allocation_error,
    clean_rich_output,
    parse_sessions_output,
    parse_usage_output,
)
from colabby.colab.provider import ColabSessionInfo
from colabby.schemas import GpuTier


def test_build_new_session_args_never_passes_high_mem_on_g4_or_l4() -> None:
    g4_args = build_new_session_args("colab", "glm53", GpuTier.G4, high_mem=True)
    assert "--high-mem" not in g4_args
    assert g4_args == ["colab", "new", "-s", "glm53", "--gpu", "G4"]

    l4_args = build_new_session_args("colab", "qwen", GpuTier.L4, high_mem=True)
    assert "--high-mem" not in l4_args

    t4_args = build_new_session_args("colab", "small", GpuTier.T4, high_mem=True)
    assert "--high-mem" in t4_args

    cpu_args = build_new_session_args("colab", "prep", GpuTier.CPU)
    assert cpu_args == ["colab", "new", "-s", "prep"]


def test_classify_allocation_errors_with_rich_box_stripping() -> None:
    rich_503 = """
╭─────────────────────────────── Traceback ───────────────────────────────╮
│  170 │   raise ServiceUnavailableError("503 Service Unavailable")      │
╰─────────────────────────────────────────────────────────────────────────╯
Error: 503 Service Unavailable
"""
    err_503 = classify_allocation_error(1, rich_503)
    assert err_503 is not None
    assert err_503.retryable is True
    assert err_503.reason == "CAPACITY_UNAVAILABLE"

    rich_412 = """
╭─────────────────────────────── Traceback ───────────────────────────────╮
│  170 │   except TooManyAssignmentsError:                               │
╰─────────────────────────────────────────────────────────────────────────╯
Allocation refused: TooManyAssignmentsError (HTTP 412 precondition failed)
"""
    err_412 = classify_allocation_error(1, rich_412)
    assert err_412 is not None
    assert err_412.retryable is False
    assert err_412.reason == "HARD_STOP"

    assert clean_rich_output("╭─╮\n│ foo │\n╰─╯\nreal error") == "real error"
    assert classify_allocation_error(0, "Session created successfully") is None


def test_parse_usage_and_sessions_output() -> None:
    usage = parse_usage_output("Available balance: 199.45 CU\nCurrent burn rate: 10.05 CU/hr")
    assert usage.balance == 199.45
    assert usage.rate_hourly == 10.05

    sessions_raw = """
│ Session       │ GPU  │ Status │
│ colabby-1234  │ G4   │ active │
"""
    parsed = parse_sessions_output(sessions_raw)
    assert len(parsed) == 1
    assert parsed[0].name == "colabby-1234"
    assert parsed[0].gpu_tier == GpuTier.G4

    bracket_raw = "[colabby-e99eda] gpu-l4-s-ass1a1-yi3equaoutny | Hardware: L4 | Shape: Standard | Variant: GPU\n"
    bracket_parsed = parse_sessions_output(bracket_raw)
    assert len(bracket_parsed) == 1
    assert bracket_parsed[0].name == "colabby-e99eda"
    assert bracket_parsed[0].gpu_tier == GpuTier.L4

    assert parse_sessions_output("No active sessions found.") == []


def test_parse_usage_ignores_colab_cli_update_banner() -> None:
    raw = """
[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)
[colab] Run 'colab update' to update.
[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json

Current balance: 400.00 compute units
Usage rate: 0.00/hr
Active assignments: 0
"""
    usage = parse_usage_output(raw)
    assert usage.balance == 400.0
    assert usage.rate_hourly == 0.0

    # Even without the [colab] prefix, an "available: 0.8.1" version notice must not shadow balance.
    unprefixed = (
        "Update available: 0.8.1\nCurrent balance: 398.25 compute units\nUsage rate: 10.05/hr"
    )
    usage2 = parse_usage_output(unprefixed)
    assert usage2.balance == 398.25
    assert usage2.rate_hourly == 10.05


def test_parse_sessions_ignores_colab_cli_notice_banners() -> None:
    raw = """
[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)
[colab] Run 'colab update' to update.
[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json

[colabby-e99eda] gpu-l4-s-ass1a1-yi3equaoutny | Hardware: L4 | Shape: Standard | Variant: GPU
"""
    parsed = parse_sessions_output(raw)
    assert len(parsed) == 1
    assert parsed[0].name == "colabby-e99eda"
    assert parsed[0].gpu_tier == GpuTier.L4

    empty_with_banner = """
[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)
[colab] No active sessions found on server.
"""
    assert parse_sessions_output(empty_with_banner) == []


def test_build_ssh_command_uses_proxy_mode_keepalives_and_control_master(
    tmp_path: Path,
) -> None:
    fake_colab = tmp_path / "colab"
    fake_colab.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_key = tmp_path / "id_ed25519_colab"
    fake_key.write_text("dummy", encoding="utf-8")
    provider = ColabCliProvider(str(fake_colab), fake_key)

    direct_cmd = provider.build_ssh_command("colabby-abc123", use_control_master=False)
    assert direct_cmd[0] == "ssh"
    assert direct_cmd[-3:] == ["root@colab", "bash", "-s"]
    assert "ServerAliveInterval=15" in direct_cmd
    assert "ServerAliveCountMax=4" in direct_cmd
    assert "ConnectTimeout=25" in direct_cmd
    assert any(
        arg.startswith("ProxyCommand=") and "ssh --proxy-mode" in arg and "colabby-abc123" in arg
        for arg in direct_cmd
    )

    sock = tmp_path / "cb-ssh-test.sock"
    mux_cmd = provider.build_ssh_command(
        "colabby-abc123", use_control_master=True, sock_path=sock
    )
    assert mux_cmd == ["ssh", "-S", str(sock), "-o", "BatchMode=yes", "root@colab", "bash", "-s"]


def test_remote_job_wrappers_are_valid_bash_and_python() -> None:
    ast.parse(_REMOTE_LOG_FOLLOWER_PY)
    launch = build_remote_job_launch_wrapper("/tmp/colabby-job-test", "echo 'hi there'\n")
    attach = build_remote_job_attach_wrapper("/tmp/colabby-job-test", skip_lines=3)
    for snippet in (launch, attach):
        check = subprocess.run(
            ["bash", "-n"],
            input=snippet,
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, check.stderr


@pytest.mark.asyncio
async def test_run_remote_script_reattaches_after_ssh_255_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify a mid-run SSH disconnect (exit 255) seamlessly re-attaches without duplicates."""
    fake_colab = tmp_path / "colab"
    fake_colab.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_key = tmp_path / "id_ed25519"
    fake_key.write_text("dummy", encoding="utf-8")

    provider = ColabCliProvider(
        str(fake_colab),
        fake_key,
        ssh_retry_backoff_sec=(0.05, 0.05),
    )

    # Helper script emulating SSH: first call forwards lines up to "STEP1" then simulates
    # an abrupt SSH proxy drop (exit 255); second call runs local bash -s to completion.
    drop_sim = tmp_path / "sim_ssh.py"
    drop_sim.write_text(
        """
import subprocess, sys

mode = sys.argv[1]
payload = sys.stdin.buffer.read()
proc = subprocess.Popen(
    ["bash", "-s"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)
assert proc.stdin is not None and proc.stdout is not None
proc.stdin.write(payload)
proc.stdin.close()

if mode == "drop":
    for raw in proc.stdout:
        sys.stdout.buffer.write(raw)
        sys.stdout.buffer.flush()
        if b"STEP1" in raw:
            proc.terminate()
            sys.stderr.write("Connection to colab-runtime closed by remote host.\\n")
            sys.stderr.write("client_loop: send disconnect: Broken pipe\\n")
            sys.stderr.flush()
            sys.exit(255)
    sys.exit(proc.wait())
else:
    for raw in proc.stdout:
        sys.stdout.buffer.write(raw)
        sys.stdout.buffer.flush()
    err = proc.stderr.read() if proc.stderr else b""
    if err:
        sys.stderr.buffer.write(err)
        sys.stderr.buffer.flush()
    sys.exit(proc.wait())
""".strip(),
        encoding="utf-8",
    )

    calls = 0

    def fake_build_ssh_command(
        session_name: str,
        *,
        use_control_master: bool = False,
        sock_path: Path | None = None,
        force: bool = False,
    ) -> list[str]:
        nonlocal calls
        del session_name, use_control_master, sock_path, force
        calls += 1
        mode = "drop" if calls == 1 else "ok"
        return [sys.executable, str(drop_sim), mode]

    async def fake_has_cm(_sock: Path) -> bool:
        return False

    async def fake_status(session_name: str) -> ColabSessionInfo | None:
        return ColabSessionInfo(name=session_name, gpu_tier=GpuTier.L4, status="active")

    monkeypatch.setattr(provider, "build_ssh_command", fake_build_ssh_command)
    monkeypatch.setattr(provider, "_has_control_master", fake_has_cm)
    monkeypatch.setattr(provider, "get_status", fake_status)

    events: list[tuple[str, str, str]] = []

    async def on_log(ph: str, lvl: str, msg: str) -> None:
        events.append((ph, lvl, msg))

    remote_script = """#!/usr/bin/env bash
set -euo pipefail
echo "COLABBY_GPU=NVIDIA L4"
echo "STEP1"
sleep 0.6
echo "STEP2"
echo "STEP3"
"""
    res = await provider.run_remote_script("colabby-test", remote_script, on_log=on_log, phase="engine")
    assert res.returncode == 0
    assert calls == 2
    assert res.detected_gpu == "NVIDIA L4"
    lines = [line for line in res.stdout.splitlines() if line.startswith("STEP")]
    assert lines == ["STEP1", "STEP2", "STEP3"]
    assert any("re-attaching to remote job" in msg for _, lvl, msg in events if lvl == "warning")


@pytest.mark.asyncio
async def test_run_remote_script_stops_immediately_when_runtime_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exit 255 fails fast when `colab status` reports the runtime is gone."""
    provider = ColabCliProvider(
        "colab",
        tmp_path / "id_ed25519",
        ssh_retry_backoff_sec=(0.01, 0.01, 0.01),
    )
    calls = 0

    def fake_build_ssh_command(
        session_name: str,
        *,
        use_control_master: bool = False,
        sock_path: Path | None = None,
        force: bool = False,
    ) -> list[str]:
        nonlocal calls
        del session_name, use_control_master, sock_path, force
        calls += 1
        return [
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('Connection to colab-runtime closed by remote host.\\n'); sys.exit(255)",
        ]

    async def fake_has_cm(_sock: Path) -> bool:
        return False

    async def fake_status(_session_name: str) -> ColabSessionInfo | None:
        return None

    monkeypatch.setattr(provider, "build_ssh_command", fake_build_ssh_command)
    monkeypatch.setattr(provider, "_has_control_master", fake_has_cm)
    monkeypatch.setattr(provider, "get_status", fake_status)

    events: list[tuple[str, str, str]] = []

    async def on_log(ph: str, lvl: str, msg: str) -> None:
        events.append((ph, lvl, msg))

    res = await provider.run_remote_script("colabby-dead", "echo hello", on_log=on_log, phase="engine")
    assert res.returncode == 255
    assert calls == 1
    assert any("is no longer active" in msg for _, lvl, msg in events if lvl == "error")


@pytest.mark.asyncio
async def test_run_remote_script_does_not_retry_non_255_script_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify genuine remote script errors (e.g., exit 1) return immediately without retry."""
    provider = ColabCliProvider(
        "colab",
        tmp_path / "id_ed25519",
        ssh_retry_backoff_sec=(0.01, 0.01),
    )
    calls = 0

    def fake_build_ssh_command(
        session_name: str,
        *,
        use_control_master: bool = False,
        sock_path: Path | None = None,
        force: bool = False,
    ) -> list[str]:
        nonlocal calls
        del session_name, use_control_master, sock_path, force
        calls += 1
        return ["bash", "-s"]

    async def fake_has_cm(_sock: Path) -> bool:
        return False

    monkeypatch.setattr(provider, "build_ssh_command", fake_build_ssh_command)
    monkeypatch.setattr(provider, "_has_control_master", fake_has_cm)

    res = await provider.run_remote_script("colabby-fail", "echo 'boom' >&2; exit 42", phase="engine")
    assert res.returncode == 42
    assert calls == 1
    assert "boom" in res.stdout


@pytest.mark.asyncio
async def test_run_remote_script_uses_force_after_429_and_fails_fast_on_403(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HTTP 429 triggers `--force` retry while HTTP 403 fails fast without retrying."""
    fake_colab = tmp_path / "colab"
    fake_colab.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_key = tmp_path / "id_ed25519"
    fake_key.write_text("dummy", encoding="utf-8")
    provider = ColabCliProvider(
        str(fake_colab),
        fake_key,
        ssh_retry_backoff_sec=(0.01, 0.01),
    )

    force_cmd = provider.build_ssh_command("colabby-429", force=True)
    assert any("ssh --proxy-mode --force" in arg for arg in force_cmd)

    # 1. HTTP 403 fails fast in 1 attempt
    calls_403 = 0

    def cmd_403(
        session_name: str,
        *,
        use_control_master: bool = False,
        sock_path: Path | None = None,
        force: bool = False,
    ) -> list[str]:
        nonlocal calls_403
        del session_name, use_control_master, sock_path, force
        calls_403 += 1
        return [
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('[colab] Forbidden (HTTP 403): refused\\n'); sys.exit(255)",
        ]

    async def fake_has_cm(_sock: Path) -> bool:
        return False

    async def fake_status(session_name: str) -> ColabSessionInfo | None:
        return ColabSessionInfo(name=session_name, gpu_tier=GpuTier.A100, status="active")

    monkeypatch.setattr(provider, "build_ssh_command", cmd_403)
    monkeypatch.setattr(provider, "_has_control_master", fake_has_cm)
    monkeypatch.setattr(provider, "get_status", fake_status)

    res_403 = await provider.run_remote_script("colabby-403", "echo hi", phase="engine")
    assert res_403.returncode == 255
    assert calls_403 == 1

    # 2. HTTP 429 retries with force=True on the next attempt and succeeds
    seen_force: list[bool] = []

    def cmd_429(
        session_name: str,
        *,
        use_control_master: bool = False,
        sock_path: Path | None = None,
        force: bool = False,
    ) -> list[str]:
        del session_name, use_control_master, sock_path
        seen_force.append(force)
        if len(seen_force) == 1:
            return [
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('[colab] Already-active SSH session (HTTP 429)\\n'); sys.exit(255)",
            ]
        return ["bash", "-s"]

    monkeypatch.setattr(provider, "build_ssh_command", cmd_429)
    res_429 = await provider.run_remote_script("colabby-429", "echo recovered", phase="engine")
    assert res_429.returncode == 0
    assert seen_force == [False, True]
    assert "recovered" in res_429.stdout
