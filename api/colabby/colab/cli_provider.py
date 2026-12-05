"""Real google-colab-cli adapter enforcing Colab G4 & SSH gotchas."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import re
import subprocess

from ..schemas import GpuTier
from .provider import (
    ColabAllocationError,
    ColabError,
    ColabSessionInfo,
    ColabUsageInfo,
    LogCallback,
    RemoteExecResult,
)
from .tunnel import control_socket_path

_RICH_BORDER_RE = re.compile(r"^[╭│╰]")
_HARD_STOP_RE = re.compile(
    r"Allocation refused|precondition failed|Backend rejected|TooManyAssignmentsError|"
    r"Too Many Requests|Unauthorized|Forbidden|not entitled|no quota|insufficient|"
    r"invalid_grant|token.*expired|HTTP[^0-9]*(401|403|412|429)",
    re.IGNORECASE,
)
_RETRYABLE_RE = re.compile(
    r"Service\s*Unavailable|503|502|504|ReadTimeout|timed out|Temporary|capacity|"
    r"Resource\s*Exhausted",
    re.IGNORECASE,
)
_MISSING_SESSION_RE = re.compile(
    r"not found|no active sessions|does not exist",
    re.IGNORECASE,
)
_BRACKET_SESSION_RE = re.compile(r"^\[([^\]]+)\]\s*(.*)$")
_HARDWARE_TIER_RE = re.compile(r"Hardware:\s*([A-Za-z0-9_-]+)", re.IGNORECASE)
_CLI_ERROR_RE = re.compile(
    r"Error:|Traceback|Service Unavailable|Allocation refused|Backend rejected",
    re.IGNORECASE,
)
_COLAB_NOTICE_RE = re.compile(r"^\[colab\]\s+", re.IGNORECASE)
_GPU_MARKER_RE = re.compile(r"COLABBY_GPU=(.+)")
_EXPLICIT_BALANCE_RE = re.compile(
    r"\bbalance\b[^\n0-9]*([0-9]+(?:\.[0-9]+)?)(?!\.[0-9])", re.IGNORECASE
)
_CU_AMOUNT_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(?:compute\s+units?|CU)\b", re.IGNORECASE)
_BALANCE_RE = re.compile(
    r"\b(?:remaining|available)\b[^\n0-9]*([0-9]+(?:\.[0-9]+)?)(?!\.[0-9])", re.IGNORECASE
)
_RATE_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*(?:CU|compute\s+units?)?\s*/h(?:r|our)?", re.IGNORECASE
)

# Burn rate reference estimates used when CLI usage summary omits hourly rate.
# Calibrated from real Colab Pro/Ultra billing measurements; overridden by live `colab usage`.
TIER_EST_RATE: dict[GpuTier, float] = {
    GpuTier.CPU: 0.07,
    GpuTier.T4: 1.24,
    GpuTier.L4: 2.33,
    GpuTier.A100: 10.99,
    GpuTier.G4: 10.05,
}


def clean_rich_output(text: str) -> str:
    """Strip Rich traceback box borders and collapse whitespace for error inspection."""
    lines = [line for line in text.splitlines() if not _RICH_BORDER_RE.match(line)]
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def classify_allocation_error(returncode: int, output: str) -> ColabAllocationError | None:
    """Classify `colab new` output into hard-stop vs retryable allocation errors."""
    if returncode == 0 and not _CLI_ERROR_RE.search(output):
        return None
    cleaned = clean_rich_output(output)
    if _HARD_STOP_RE.search(cleaned):
        return ColabAllocationError(
            f"Colab rejected allocation (hard stop): {cleaned[:300]}",
            retryable=False,
            reason="HARD_STOP",
        )
    if _RETRYABLE_RE.search(cleaned):
        return ColabAllocationError(
            f"Colab capacity temporarily unavailable: {cleaned[:300]}",
            retryable=True,
            reason="CAPACITY_UNAVAILABLE",
        )
    return ColabAllocationError(
        f"Colab allocation failed (exit {returncode}): {cleaned[:300]}",
        retryable=False,
        reason="ALLOCATION_FAILED",
    )


def build_new_session_args(
    colab_bin: str,
    session_name: str,
    gpu_tier: GpuTier,
    *,
    high_mem: bool = False,
) -> list[str]:
    """Build `colab new` argument vector, enforcing G4/L4 no-`--high-mem` rules."""
    if gpu_tier == GpuTier.CPU:
        return [colab_bin, "new", "-s", session_name]
    args = [colab_bin, "new", "-s", session_name, "--gpu", gpu_tier.value]
    # G4 already allocates 176 GiB RAM / 48 vCPU; L4 is high-mem-only in colab-cli.
    if high_mem and gpu_tier not in {GpuTier.G4, GpuTier.L4}:
        args.append("--high-mem")
    return args


def strip_cli_notices(raw: str) -> str:
    """Remove `[colab] ...` status and update-check banner lines from CLI output."""
    return "\n".join(line for line in raw.splitlines() if not _COLAB_NOTICE_RE.match(line.strip()))


def parse_usage_output(raw: str) -> ColabUsageInfo:
    """Parse `colab usage` output into balance and hourly CU rate."""
    cleaned = strip_cli_notices(raw)
    balance = 0.0
    rate = 0.0
    bal_match = (
        _EXPLICIT_BALANCE_RE.search(cleaned)
        or _CU_AMOUNT_RE.search(cleaned)
        or _BALANCE_RE.search(cleaned)
    )
    if bal_match:
        balance = float(bal_match.group(1))
    rate_match = _RATE_RE.search(cleaned)
    if rate_match:
        rate = float(rate_match.group(1))
    return ColabUsageInfo(balance=balance, rate_hourly=rate, raw=raw.strip())


def _detect_tier(text: str) -> GpuTier:
    hw_match = _HARDWARE_TIER_RE.search(text)
    if hw_match:
        hw_val = hw_match.group(1).upper()
        for candidate in GpuTier:
            if candidate.value.upper() == hw_val:
                return candidate
    for candidate in GpuTier:
        if re.search(rf"\b{candidate.value}\b", text, re.IGNORECASE):
            return candidate
    return GpuTier.CPU


def parse_sessions_output(raw: str) -> list[ColabSessionInfo]:
    """Parse `colab sessions` output (both `[name] id | Hardware: ...` and table rows)."""
    if not raw.strip() or _MISSING_SESSION_RE.search(raw):
        return []
    sessions: list[ColabSessionInfo] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if (
            not stripped
            or _COLAB_NOTICE_RE.match(stripped)
            or stripped.startswith(("─", "╭", "╰", "│ Session", "NAME", "ID"))
        ):
            continue

        bracket_match = _BRACKET_SESSION_RE.match(stripped)
        if bracket_match:
            name = bracket_match.group(1).strip()
            if name:
                tier = _detect_tier(stripped)
                sessions.append(
                    ColabSessionInfo(name=name, gpu_tier=tier, status="active", raw=stripped)
                )
            continue

        cleaned = stripped.strip("│|").strip()
        parts = [p.strip() for p in re.split(r"[│|\t]+|\s{2,}", cleaned) if p.strip()]
        if not parts:
            continue
        name = parts[0]
        if name.lower() in {"session", "name", "sessions"}:
            continue
        tier = _detect_tier(cleaned)
        sessions.append(ColabSessionInfo(name=name, gpu_tier=tier, status="active", raw=cleaned))
    return sessions


class ColabCliProvider:
    """ColabProvider backed by the official `google-colab-cli` binary."""

    is_mock = False

    def __init__(self, colab_bin: str, ssh_key_path: Path) -> None:
        self.colab_bin = colab_bin
        self.ssh_key_path = ssh_key_path

    def _ensure_cli(self) -> None:
        if not Path(self.colab_bin).exists():
            import shutil

            if shutil.which(self.colab_bin) is None:
                raise ColabError(
                    f"google-colab-cli not found at '{self.colab_bin}'. "
                    "Install it and run `colab login` first."
                )

    def ensure_ssh_key(self) -> Path:
        """Ensure an ed25519 SSH key exists (Colab rejects RSA keys)."""
        if self.ssh_key_path.exists():
            return self.ssh_key_path
        self.ssh_key_path.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [
                "ssh-keygen",
                "-t",
                "ed25519",
                "-N",
                "",
                "-C",
                "colabby-cli",
                "-f",
                str(self.ssh_key_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise ColabError(f"Failed to generate ed25519 SSH key: {proc.stderr.strip()}")
        return self.ssh_key_path

    async def _run_cli(
        self, args: list[str], *, extra_env: dict[str, str] | None = None
    ) -> tuple[int, str]:
        self._ensure_cli()
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)

        def _exec() -> subprocess.CompletedProcess[str]:
            return subprocess.run(args, capture_output=True, text=True, env=env, check=False)

        try:
            proc = await asyncio.to_thread(_exec)
        except OSError as exc:
            raise ColabError(f"Failed executing '{args[0]}': {exc}") from exc
        combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
        return proc.returncode, combined

    async def create_session(self, session_name: str, gpu_tier: GpuTier) -> ColabSessionInfo:
        """Allocate a Colab session via `colab new`."""
        self.ensure_ssh_key()
        args = build_new_session_args(self.colab_bin, session_name, gpu_tier)
        rc, output = await self._run_cli(
            args,
            extra_env={
                "COLAB_CLI_ASSIGN_RETRIES": "0",
                "COLAB_CLI_RETRY_BACKOFF": "1",
            },
        )
        err = classify_allocation_error(rc, output)
        if err is not None:
            raise err
        return ColabSessionInfo(name=session_name, gpu_tier=gpu_tier, status="active", raw=output)

    async def get_status(self, session_name: str) -> ColabSessionInfo | None:
        """Check whether a named session is currently active."""
        rc, output = await self._run_cli([self.colab_bin, "status", "-s", session_name])
        if rc != 0 or _MISSING_SESSION_RE.search(output):
            return None
        cleaned_output = strip_cli_notices(output)
        tier = GpuTier.CPU
        for candidate in GpuTier:
            if re.search(rf"\b{candidate.value}\b", cleaned_output, re.IGNORECASE):
                tier = candidate
                break
        return ColabSessionInfo(name=session_name, gpu_tier=tier, status="active", raw=output)

    async def list_sessions(self) -> list[ColabSessionInfo]:
        """List active Colab sessions."""
        rc, output = await self._run_cli([self.colab_bin, "sessions"])
        if rc != 0 and _MISSING_SESSION_RE.search(output):
            return []
        if rc != 0:
            raise ColabError(f"colab sessions failed: {clean_rich_output(output)}")
        return parse_sessions_output(output)

    async def get_usage(self) -> ColabUsageInfo:
        """Read Compute Unit balance and burn rate."""
        rc, output = await self._run_cli([self.colab_bin, "usage"])
        if rc != 0:
            raise ColabError(f"colab usage failed: {clean_rich_output(output)}")
        sessions = await self.list_sessions()
        usage = parse_usage_output(output)
        usage.active_sessions = len(sessions)
        return usage

    async def stop_session(self, session_name: str) -> bool:
        """Stop and release a Colab session."""
        rc, output = await self._run_cli([self.colab_bin, "stop", "-s", session_name])
        if rc != 0 and not _MISSING_SESSION_RE.search(output):
            raise ColabError(f"colab stop failed: {clean_rich_output(output)}")
        return True

    async def _has_control_master(self, sock_path: Path) -> bool:
        """Return True if an OpenSSH ControlMaster socket is live for this session."""
        if not sock_path.exists():
            return False
        try:
            proc = await asyncio.create_subprocess_exec(
                "ssh",
                "-O",
                "check",
                "-S",
                str(sock_path),
                "root@colab",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            rc = await asyncio.wait_for(proc.wait(), timeout=3.0)
            return rc == 0
        except Exception:
            return False

    async def run_remote_script(
        self,
        session_name: str,
        script: str,
        *,
        on_log: LogCallback | None = None,
        phase: str = "remote",
    ) -> RemoteExecResult:
        """Stream a bash script over SSH (multiplexed via ControlMaster when open, else colab ssh)."""
        sock_path = control_socket_path(session_name)
        if await self._has_control_master(sock_path):
            cmd = [
                "ssh",
                "-S",
                str(sock_path),
                "-o",
                "BatchMode=yes",
                "root@colab",
                "bash",
                "-s",
            ]
        else:
            self._ensure_cli()
            key_path = self.ensure_ssh_key()
            cmd = [
                self.colab_bin,
                "ssh",
                "-s",
                session_name,
                "-i",
                str(key_path),
                "--",
                "bash",
                "-s",
            ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        assert proc.stdin is not None
        assert proc.stdout is not None
        proc.stdin.write(script.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        lines: list[str] = []
        detected_gpu = ""
        while True:
            raw_line = await proc.stdout.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            lines.append(line)
            gpu_match = _GPU_MARKER_RE.search(line)
            if gpu_match:
                detected_gpu = gpu_match.group(1).strip()
            if on_log is not None and line:
                await on_log(phase, "info", line)

        rc = await proc.wait()
        return RemoteExecResult(
            returncode=rc,
            stdout="\n".join(lines),
            detected_gpu=detected_gpu,
        )
