"""Tests for google-colab-cli command generation, error classification, and output parsing."""

from __future__ import annotations

from colabby.colab.cli_provider import (
    build_new_session_args,
    classify_allocation_error,
    clean_rich_output,
    parse_sessions_output,
    parse_usage_output,
)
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
