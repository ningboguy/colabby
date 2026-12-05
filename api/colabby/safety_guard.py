"""macOS sleep prevention and detached deadline kill-switch for real Colab GPU sessions."""

from __future__ import annotations

from contextlib import suppress
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys


class SessionSafetyGuard:
    """Prevents macOS idle sleep during active GPU sessions and arms detached `colab stop` timers."""

    def __init__(self, *, colab_bin: str, enabled: bool = True) -> None:
        self.colab_bin = colab_bin
        self.enabled = enabled
        self._active_sessions: set[str] = set()
        self._caffeinate_proc: subprocess.Popen[bytes] | None = None
        self._timer_pids: dict[str, int] = {}

    @staticmethod
    def _pid_file(session_id: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in session_id)[:32]
        return Path(f"/tmp/colabby-deadline-{safe}.pid")

    def _ensure_caffeinate(self) -> None:
        if not self.enabled or sys.platform != "darwin":
            return
        if self._caffeinate_proc is not None and self._caffeinate_proc.poll() is None:
            return
        caffeinate_bin = shutil.which("caffeinate")
        if not caffeinate_bin:
            return
        with suppress(OSError):
            self._caffeinate_proc = subprocess.Popen(
                [caffeinate_bin, "-i", "-w", str(os.getpid())],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def _release_caffeinate_if_idle(self) -> None:
        if self._active_sessions:
            return
        proc = self._caffeinate_proc
        self._caffeinate_proc = None
        if proc is not None and proc.poll() is None:
            with suppress(OSError):
                proc.terminate()

    def build_deadline_command(self, colab_session_name: str, delay_sec: int) -> list[str]:
        """Build the detached `nohup sh -c` command for deadline `colab stop` fallback."""
        shell_cmd = (
            f"sleep {max(60, delay_sec)} && "
            f"{shlex.quote(self.colab_bin)} stop -s {shlex.quote(colab_session_name)}"
        )
        return ["nohup", "sh", "-c", shell_cmd]

    def arm_session(
        self,
        session_id: str,
        colab_session_name: str,
        max_duration_min: int,
        *,
        grace_sec: int = 60,
    ) -> int | None:
        """Acquire sleep inhibition and arm a detached deadline kill-switch for `session_id`."""
        if not self.enabled:
            return None
        self.disarm_timer(session_id)
        self._active_sessions.add(session_id)
        self._ensure_caffeinate()

        delay_sec = max(60, int(max_duration_min) * 60 + max(0, grace_sec))
        cmd = self.build_deadline_command(colab_session_name, delay_sec)
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            return None

        self._timer_pids[session_id] = proc.pid
        with suppress(OSError):
            self._pid_file(session_id).write_text(str(proc.pid), encoding="utf-8")
        return proc.pid

    def disarm_timer(self, session_id: str) -> None:
        """Cancel any detached deadline kill-switch process for `session_id`."""
        pid = self._timer_pids.pop(session_id, None)
        pid_file = self._pid_file(session_id)
        if pid is None and pid_file.exists():
            with suppress(OSError, ValueError):
                pid = int(pid_file.read_text(encoding="utf-8").strip())
        if pid is not None:
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pid, signal.SIGTERM)
        with suppress(OSError):
            pid_file.unlink(missing_ok=True)

    def disarm_session(self, session_id: str) -> None:
        """Disarm the deadline timer and release sleep inhibition when no GPU session remains."""
        self.disarm_timer(session_id)
        self._active_sessions.discard(session_id)
        self._release_caffeinate_if_idle()

    def disarm_all(self) -> None:
        """Disarm all timers and release sleep inhibition."""
        for sid in list(self._timer_pids.keys()) + list(self._active_sessions):
            self.disarm_timer(sid)
        self._active_sessions.clear()
        self._release_caffeinate_if_idle()
