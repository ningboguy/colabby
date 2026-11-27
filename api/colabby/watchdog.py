"""Background Watchdog enforcing idle auto-stop, max runtime, CU caps, and orphan checks."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import datetime, timezone

from .db import Database
from .orchestrator import SessionOrchestrator
from .schemas import LifecycleMode, SessionKind, SessionRecord, SessionStatus


class Watchdog:
    """Supervises active Colab sessions to prevent idle CU burn or runaway costs."""

    def __init__(
        self,
        *,
        db: Database,
        orchestrator: SessionOrchestrator,
        poll_interval_sec: float = 15.0,
    ) -> None:
        self.db = db
        self.orchestrator = orchestrator
        self.poll_interval_sec = poll_interval_sec
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    def start(self) -> None:
        """Start the background watchdog polling loop."""
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        """Stop the background watchdog polling loop."""
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        self._task = None

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            with suppress(Exception):
                await self.run_once()
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval_sec)
            except asyncio.TimeoutError:
                continue

    async def run_once(self) -> list[str]:
        """Evaluate all active sessions and orphan VMs once; returns stopped/cleaned IDs."""
        stopped: list[str] = await self.orchestrator.reconcile_sessions(on_startup=False)
        now = datetime.now(timezone.utc)
        active = self.db.get_active_sessions()

        for sess in active:
            if sess.status == SessionStatus.STOPPING:
                continue
            in_flight = self.orchestrator.has_in_flight_requests(sess.id)
            reason = self._check_guardrails(sess, now=now, in_flight=in_flight)
            if reason is not None:
                await self.orchestrator.stop_session(sess.id, reason=reason)
                stopped.append(sess.id)
                continue

            if sess.started_at:
                started = datetime.fromisoformat(sess.started_at)
                elapsed_hr = max(0.0, (now - started).total_seconds() / 3600.0)
                est_spent = round(elapsed_hr * sess.cu_rate_hourly, 4)
                self.db.update_session(
                    sess.id,
                    cu_spent_est=est_spent,
                    tunnel_healthy=(
                        self.orchestrator.tunnel.healthy
                        if sess.status == SessionStatus.RUNNING
                        and sess.kind in (SessionKind.LLM, SessionKind.MEDIA)
                        else False
                    ),
                )
        return stopped

    @staticmethod
    def _check_guardrails(
        sess: SessionRecord, *, now: datetime, in_flight: bool = False
    ) -> str | None:
        if sess.started_at:
            started = datetime.fromisoformat(sess.started_at)
            elapsed_min = max(0.0, (now - started).total_seconds() / 60.0)
            est_cu = (elapsed_min / 60.0) * sess.cu_rate_hourly
            if est_cu >= sess.cu_budget_cap:
                return f"CU budget cap reached ({est_cu:.2f} >= {sess.cu_budget_cap:.2f} CU)"
            if elapsed_min >= sess.max_duration_min:
                return f"Max runtime reached ({elapsed_min:.1f} >= {sess.max_duration_min} min)"

        if (
            sess.status == SessionStatus.RUNNING
            and sess.lifecycle_mode == LifecycleMode.IDLE_AUTO_STOP
            and not in_flight
        ):
            anchor = sess.last_activity_at or sess.ready_at or sess.started_at
            if anchor:
                idle_min = max(0.0, (now - datetime.fromisoformat(anchor)).total_seconds() / 60.0)
                if idle_min >= sess.idle_timeout_min:
                    return f"Idle auto-stop ({idle_min:.1f} >= {sess.idle_timeout_min} min idle)"

        return None
