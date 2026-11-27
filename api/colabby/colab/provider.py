"""Colab provider interfaces, errors, and normalized dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Awaitable, Callable, Protocol

from ..schemas import GpuTier

LogCallback = Callable[[str, str, str], Awaitable[None]]


class ColabError(Exception):
    """Base error for Colab runtime operations."""


class ColabAllocationError(ColabError):
    """Error raised when Colab refuses or cannot allocate a runtime."""

    def __init__(self, message: str, *, retryable: bool, reason: str = "UNKNOWN") -> None:
        super().__init__(message)
        self.retryable = retryable
        self.reason = reason


@dataclass(slots=True)
class ColabSessionInfo:
    """Normalized representation of an active Colab session."""

    name: str
    gpu_tier: GpuTier
    actual_gpu: str = ""
    status: str = "active"
    raw: str = ""


@dataclass(slots=True)
class ColabUsageInfo:
    """Normalized Compute Unit balance and burn rate."""

    balance: float
    rate_hourly: float
    active_sessions: int = 0
    raw: str = ""


@dataclass(slots=True)
class RemoteExecResult:
    """Result of executing a bash script on a Colab runtime via SSH."""

    returncode: int
    stdout: str = ""
    stderr: str = ""
    detected_gpu: str = ""
    extra: dict[str, str] = field(default_factory=dict)


class ColabProvider(Protocol):
    """Abstract runtime backend for provisioning and managing Colab sessions."""

    is_mock: bool

    async def create_session(self, session_name: str, gpu_tier: GpuTier) -> ColabSessionInfo:
        """Allocate a new Colab session for the given compute tier."""

    async def get_status(self, session_name: str) -> ColabSessionInfo | None:
        """Return session info if active, or None if missing/stopped."""

    async def list_sessions(self) -> list[ColabSessionInfo]:
        """List all active Colab sessions."""

    async def get_usage(self) -> ColabUsageInfo:
        """Fetch current CU balance and hourly burn rate."""

    async def stop_session(self, session_name: str) -> bool:
        """Stop and delete a Colab session."""

    async def run_remote_script(
        self,
        session_name: str,
        script: str,
        *,
        on_log: LogCallback | None = None,
        phase: str = "remote",
    ) -> RemoteExecResult:
        """Execute a bash script on the remote Colab session over SSH."""
