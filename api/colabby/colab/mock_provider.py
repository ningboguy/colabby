"""Offline MockColabProvider for zero-CU local development and testing."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import time

from ..schemas import GpuTier
from .cli_provider import TIER_EST_RATE
from .provider import (
    ColabAllocationError,
    ColabSessionInfo,
    ColabUsageInfo,
    LogCallback,
    RemoteExecResult,
)

_MOCK_GPU_NAMES: dict[GpuTier, str] = {
    GpuTier.CPU: "CPU Runtime (2 vCPU / 12.7 GiB RAM)",
    GpuTier.T4: "Tesla T4 (15.0 GiB VRAM)",
    GpuTier.L4: "NVIDIA L4 (22.5 GiB VRAM)",
    GpuTier.A100: "NVIDIA A100-SXM4-40GB (40.0 GiB VRAM)",
    GpuTier.G4: "NVIDIA RTX PRO 6000 Blackwell Server Edition (95.6 GiB VRAM)",
}


@dataclass(slots=True)
class _MockSession:
    name: str
    gpu_tier: GpuTier
    created_monotonic: float


class MockColabProvider:
    """In-memory Colab simulator that spends 0 CU."""

    is_mock = True

    def __init__(self, *, initial_balance: float = 200.0, step_delay_sec: float = 0.05) -> None:
        self.balance = initial_balance
        self.step_delay_sec = step_delay_sec
        self._sessions: dict[str, _MockSession] = {}
        self.fail_next_with: ColabAllocationError | None = None
        self.created_history: list[tuple[str, GpuTier]] = []
        self.stopped_history: list[str] = []

    async def create_session(self, session_name: str, gpu_tier: GpuTier) -> ColabSessionInfo:
        """Simulate allocating a Colab session."""
        await asyncio.sleep(self.step_delay_sec)
        if self.fail_next_with is not None:
            err = self.fail_next_with
            self.fail_next_with = None
            raise err
        self._sessions[session_name] = _MockSession(
            name=session_name,
            gpu_tier=gpu_tier,
            created_monotonic=time.monotonic(),
        )
        self.created_history.append((session_name, gpu_tier))
        return ColabSessionInfo(
            name=session_name,
            gpu_tier=gpu_tier,
            actual_gpu=_MOCK_GPU_NAMES[gpu_tier],
            status="active",
        )

    async def get_status(self, session_name: str) -> ColabSessionInfo | None:
        """Return active mock session info if present."""
        sess = self._sessions.get(session_name)
        if sess is None:
            return None
        return ColabSessionInfo(
            name=sess.name,
            gpu_tier=sess.gpu_tier,
            actual_gpu=_MOCK_GPU_NAMES[sess.gpu_tier],
            status="active",
        )

    async def list_sessions(self) -> list[ColabSessionInfo]:
        """List all active mock sessions."""
        return [
            ColabSessionInfo(
                name=s.name,
                gpu_tier=s.gpu_tier,
                actual_gpu=_MOCK_GPU_NAMES[s.gpu_tier],
                status="active",
            )
            for s in self._sessions.values()
        ]

    async def get_usage(self) -> ColabUsageInfo:
        """Compute simulated CU burn rate across active mock sessions."""
        total_rate = sum(TIER_EST_RATE[s.gpu_tier] for s in self._sessions.values())
        return ColabUsageInfo(
            balance=round(self.balance, 2),
            rate_hourly=round(total_rate, 2),
            active_sessions=len(self._sessions),
        )

    async def stop_session(self, session_name: str) -> bool:
        """Stop an active mock session and deduct simulated elapsed CU."""
        sess = self._sessions.pop(session_name, None)
        if sess is not None:
            elapsed_hours = max(0.0, (time.monotonic() - sess.created_monotonic) / 3600.0)
            self.balance = max(0.0, self.balance - elapsed_hours * TIER_EST_RATE[sess.gpu_tier])
        self.stopped_history.append(session_name)
        return True

    async def run_remote_script(
        self,
        session_name: str,
        script: str,
        *,
        on_log: LogCallback | None = None,
        phase: str = "remote",
    ) -> RemoteExecResult:
        """Simulate remote script stages cleanly without touching any cloud host."""
        sess = self._sessions.get(session_name)
        tier = sess.gpu_tier if sess else GpuTier.G4
        gpu_label = _MOCK_GPU_NAMES[tier]

        simulated_steps = [
            f"[mock] Connected to {session_name} ({gpu_label})",
            f"COLABBY_GPU={gpu_label}",
        ]
        if "rclone" in script:
            simulated_steps.append("[mock] Syncing artifacts with Google Drive Vault (rclone)...")
        if "project-maya" in script:
            simulated_steps.append(
                "[mock] Restoring Project Maya (sm_120) & packing EXL3 weights..."
            )
        elif "llama-server" in script:
            simulated_steps.append("[mock] Preparing llama.cpp CUDA server & GGUF weights...")
        elif "vllm" in script:
            simulated_steps.append("[mock] Preparing vLLM server & model weights...")
        elif "snapshot_download" in script:
            simulated_steps.append("[mock] Downloading Hugging Face repository on CPU runtime...")
        simulated_steps.append("[mock] Remote command completed with exit code 0.")

        for line in simulated_steps:
            await asyncio.sleep(self.step_delay_sec)
            if on_log is not None:
                await on_log(phase, "info", line)

        return RemoteExecResult(
            returncode=0,
            stdout="\n".join(simulated_steps),
            detected_gpu=gpu_label,
        )
