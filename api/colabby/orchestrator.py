"""Session orchestrator managing Colab allocations, retries, logs, and kill switches."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
import random
import re
import shlex
import time
from typing import AsyncIterator
import uuid

from .colab.cli_provider import TIER_EST_RATE
from .colab.provider import (
    ColabAllocationError,
    ColabError,
    ColabProvider,
    ColabSessionInfo,
    ColabUsageInfo,
)
from .colab.tunnel import TunnelManager
from .config import Settings
from .db import Database, utc_now_iso
from .drive.prep_worker import PrepWorker
from .drive.vault import DriveVault
from .engines.base import get_engine_runner
from .safety_guard import SessionSafetyGuard
from .schemas import (
    GpuTier,
    LifecycleMode,
    ModelRecord,
    SessionKind,
    SessionLogRecord,
    SessionRecord,
    SessionStatus,
    StartSessionRequest,
    StoragePolicy,
    UpdateLifecycleRequest,
)

_CAPACITY_BACKOFF_SEC = [30, 45, 60, 90, 120]
_RCLONE_STATS_RE = re.compile(
    r"(?:Transferred:|NOTICE:)\s+(?:Transferred:\s+)?(\d[^,\n]*?/[^,\n]+?),\s*(\d+(?:\.\d+)?%|-),\s*([^,\n]+?/s)(?:,\s*ETA\s+([^\s,\n]+))?"
)


def parse_transfer_progress(message: str) -> str | None:
    """Extract a concise progress/speed summary from HF download or rclone stats lines."""
    text = message.strip()
    if text.startswith("[download]"):
        detail = text[len("[download]") :].strip()
        return f"HF: {detail}" if detail else None
    match = _RCLONE_STATS_RE.search(text)
    if not match:
        return None
    transferred, pct, speed, eta = match.groups()
    parts = [f"Drive: {transferred.strip()}"]
    if pct != "-":
        parts[0] += f" ({pct})"
    parts.append(speed.strip())
    if eta and eta != "-":
        parts.append(f"ETA {eta}")
    return " · ".join(parts)


class OrchestratorError(Exception):
    """Domain error raised by SessionOrchestrator."""


class SessionOrchestrator:
    """Coordinates LLM runtime sessions, CPU prep jobs, log streaming, and shutdown."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        provider: ColabProvider,
        tunnel: TunnelManager,
        vault: DriveVault,
        capacity_backoff_sec: list[int] | None = None,
        max_capacity_attempts: int = 8,
    ) -> None:
        self.settings = settings
        self.db = db
        self.provider = provider
        self.tunnel = tunnel
        self.vault = vault
        self.prep_worker = PrepWorker(vault, hf_token=settings.hf_token)
        self.safety_guard = SessionSafetyGuard(
            colab_bin=settings.colab_bin,
            enabled=not provider.is_mock,
        )
        self.capacity_backoff_sec = capacity_backoff_sec or list(_CAPACITY_BACKOFF_SEC)
        self.max_capacity_attempts = max_capacity_attempts

        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._subscribers: dict[str, set[asyncio.Queue[SessionLogRecord]]] = {}
        self._in_flight: dict[str, int] = {}
        self._start_lock = asyncio.Lock()
        self._autostart_lock = asyncio.Lock()
        self._status_lock = asyncio.Lock()
        self._status_cache: tuple[float, ColabUsageInfo, list[ColabSessionInfo]] | None = None
        self._status_ttl_sec = 15.0

    def is_auto_start_enabled(self) -> bool:
        """Return True if incoming `/v1` requests should auto-boot a GPU when offline."""
        stored = self.db.get_setting("auto_start_on_request", default=None)
        if isinstance(stored, bool):
            return stored
        return bool(self.settings.auto_start_on_request)

    def set_auto_start_enabled(self, enabled: bool) -> None:
        """Persist the scale-from-zero auto-boot preference."""
        self.db.set_setting("auto_start_on_request", bool(enabled))

    def begin_request(self, session_id: str) -> None:
        """Mark an in-flight inference request and bump activity count."""
        self._in_flight[session_id] = self._in_flight.get(session_id, 0) + 1
        self.record_activity(session_id)

    def end_request(self, session_id: str) -> None:
        """Complete an in-flight request and refresh `last_activity_at` on completion."""
        cur = self._in_flight.get(session_id, 0)
        if cur <= 1:
            self._in_flight.pop(session_id, None)
        else:
            self._in_flight[session_id] = cur - 1
        self.db.update_session(session_id, last_activity_at=utc_now_iso())

    def has_in_flight_requests(self, session_id: str) -> bool:
        """Return True if `session_id` currently has streaming or pending HTTP requests."""
        return self._in_flight.get(session_id, 0) > 0

    @asynccontextmanager
    async def track_request(self, session_id: str) -> AsyncIterator[None]:
        """Context manager suppressing idle auto-stop while an HTTP request is active."""
        self.begin_request(session_id)
        try:
            yield
        finally:
            self.end_request(session_id)

    def invalidate_usage_cache(self) -> None:
        """Invalidate cached `colab usage` and `colab sessions` snapshots."""
        self._status_cache = None

    async def get_cached_usage_and_sessions(
        self, *, force: bool = False
    ) -> tuple[ColabUsageInfo, list[ColabSessionInfo]]:
        """Return `(usage, live_sessions)`, TTL-cached in real mode to avoid CLI polling storms."""
        if self.provider.is_mock or force:
            usage = await self.provider.get_usage()
            sessions = await self.provider.list_sessions()
            self._status_cache = (time.monotonic(), usage, sessions)
            return usage, sessions

        async with self._status_lock:
            now = time.monotonic()
            if (
                self._status_cache is not None
                and (now - self._status_cache[0]) < self._status_ttl_sec
            ):
                return self._status_cache[1], self._status_cache[2]
            usage = await self.provider.get_usage()
            sessions = await self.provider.list_sessions()
            self._status_cache = (time.monotonic(), usage, sessions)
            return usage, sessions

    def subscribe_logs(self, session_id: str) -> asyncio.Queue[SessionLogRecord]:
        """Register an SSE log subscriber queue for `session_id`."""
        queue: asyncio.Queue[SessionLogRecord] = asyncio.Queue(maxsize=500)
        self._subscribers.setdefault(session_id, set()).add(queue)
        return queue

    def unsubscribe_logs(self, session_id: str, queue: asyncio.Queue[SessionLogRecord]) -> None:
        """Remove an SSE subscriber queue."""
        subs = self._subscribers.get(session_id)
        if subs is not None:
            subs.discard(queue)
            if not subs:
                self._subscribers.pop(session_id, None)

    async def emit_log(self, session_id: str, phase: str, level: str, message: str) -> None:
        """Persist a log line and fan it out to live SSE subscribers."""
        detail = parse_transfer_progress(message)
        if detail:
            self.db.update_session(session_id, status_detail=detail)
        rec = self.db.append_log(session_id, phase, level, message)
        for queue in list(self._subscribers.get(session_id, ())):
            if queue.full():
                with suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with suppress(asyncio.QueueFull):
                queue.put_nowait(rec)

    def get_active_llm_session(self) -> SessionRecord | None:
        """Return the currently active LLM session if one exists."""
        active = self.db.get_active_sessions(SessionKind.LLM)
        return active[0] if active else None

    def get_active_media_session(self) -> SessionRecord | None:
        """Return the currently active ComfyUI media session if one exists."""
        active = self.db.get_active_sessions(SessionKind.MEDIA)
        return active[0] if active else None

    def get_active_gpu_session(self) -> SessionRecord | None:
        """Return whichever active GPU session (`llm` or `media`) is currently occupying a GPU."""
        return self.get_active_llm_session() or self.get_active_media_session()

    async def start_llm_session(self, req: StartSessionRequest) -> SessionRecord:
        """Validate model & single-GPU guard, create DB row, and launch async startup."""
        async with self._start_lock:
            model = self.db.get_model(req.model_slug)
            if model is None:
                raise OrchestratorError(f"Unknown model slug: {req.model_slug}")
            existing = self.get_active_gpu_session()
            if existing is not None:
                raise OrchestratorError(
                    f"A GPU session ({existing.id} / {existing.model_slug}) is already active. "
                    "Stop it first before starting another."
                )

            sid = uuid.uuid4().hex[:10]
            colab_name = f"colabby-{sid[:6]}"
            gpu_tier = req.gpu_tier or model.recommended_gpu
            ctx = req.context_length or model.default_ctx
            if ctx > model.max_ctx:
                ctx = model.max_ctx
            storage_policy = req.storage_policy or model.storage_policy
            idle_timeout_min = (
                req.idle_timeout_min
                if req.idle_timeout_min is not None
                else self.settings.default_idle_timeout_min
            )
            max_duration_min = (
                req.max_duration_min
                if req.max_duration_min is not None
                else self.settings.default_max_duration_min
            )
            cu_budget_cap = (
                req.cu_budget_cap
                if req.cu_budget_cap is not None
                else self.settings.default_cu_budget_cap
            )
            kind = SessionKind.MEDIA if model.engine.value == "comfyui" else SessionKind.LLM
            remote_port = (
                self.settings.remote_comfyui_port
                if kind == SessionKind.MEDIA
                else self.settings.remote_llm_port
            )

            record = SessionRecord(
                id=sid,
                colab_session_name=colab_name,
                kind=kind,
                model_slug=model.slug,
                engine=model.engine,
                gpu_tier=gpu_tier,
                context_length=ctx,
                storage_policy=storage_policy,
                lifecycle_mode=req.lifecycle_mode,
                idle_timeout_min=idle_timeout_min,
                max_duration_min=max_duration_min,
                cu_budget_cap=cu_budget_cap,
                status=SessionStatus.QUEUED,
                status_detail="Queued for Colab allocation",
                local_port=self.settings.tunnel_local_port,
                remote_port=remote_port,
                cu_rate_hourly=TIER_EST_RATE[gpu_tier],
                created_at=utc_now_iso(),
            )
            self.db.create_session(record)
            await self.emit_log(
                sid,
                "init",
                "info",
                f"Queued {model.name} on {gpu_tier.value} (ctx={ctx}, policy={storage_policy.value})",
            )
            fallback_tiers = [t for t in dict.fromkeys(req.fallback_gpu_tiers) if t != gpu_tier]
            task = asyncio.create_task(
                self._run_llm_lifecycle(
                    sid,
                    model,
                    save_to_drive=req.save_to_drive,
                    fallback_gpu_tiers=fallback_tiers,
                )
            )
            self._tasks[sid] = task
            return record

    async def start_prep_session(self, model_slug: str) -> SessionRecord:
        """Launch a cheap CPU Colab session to download/pack `model_slug` into Google Drive."""
        model = self.db.get_model(model_slug)
        if model is None:
            raise OrchestratorError(f"Unknown model slug: {model_slug}")
        for active in self.db.get_active_sessions(SessionKind.PREP):
            if active.model_slug == model_slug:
                raise OrchestratorError(
                    f"Prep job for {model_slug} is already running ({active.id})."
                )

        quota = await self.vault.get_quota()
        needed_bytes = int(model.size_gb * (1024**3))
        if needed_bytes > quota.free_bytes:
            raise OrchestratorError(
                f"Insufficient Google Drive space for {model.slug} "
                f"({model.size_gb:.1f} GiB needed, {quota.free_bytes / (1024**3):.1f} GiB free)."
            )

        sid = uuid.uuid4().hex[:10]
        record = SessionRecord(
            id=sid,
            colab_session_name=f"colabby-prep-{sid[:6]}",
            kind=SessionKind.PREP,
            model_slug=model.slug,
            engine=model.engine,
            gpu_tier=GpuTier.CPU,
            context_length=model.default_ctx,
            storage_policy=StoragePolicy.DRIVE_CACHED,
            lifecycle_mode=LifecycleMode.RUN_ONCE,
            idle_timeout_min=15,
            max_duration_min=180,
            cu_budget_cap=2.0,
            status=SessionStatus.QUEUED,
            status_detail="Queued CPU prep job",
            local_port=0,
            remote_port=0,
            cu_rate_hourly=TIER_EST_RATE[GpuTier.CPU],
            created_at=utc_now_iso(),
        )
        self.db.create_session(record)
        await self.emit_log(
            sid, "prep", "info", f"Queued CPU Drive-caching job for {model.hf_repo}"
        )
        task = asyncio.create_task(self._run_prep_lifecycle(sid, model))
        self._tasks[sid] = task
        return record

    async def _allocate_with_retry(
        self,
        session: SessionRecord,
        *,
        fallback_gpu_tiers: list[GpuTier] | None = None,
        attempts_per_tier: int = 2,
    ) -> str:
        """Allocate Colab runtime with jittered backoff and optional fallback GPU tiers."""
        tier_queue: list[GpuTier] = [session.gpu_tier]
        for tier in fallback_gpu_tiers or []:
            if tier not in tier_queue:
                tier_queue.append(tier)

        has_fallbacks = len(tier_queue) > 1
        for tier_idx, active_tier in enumerate(tier_queue):
            is_last_tier = tier_idx == len(tier_queue) - 1
            max_attempts = (
                self.max_capacity_attempts
                if (is_last_tier or not has_fallbacks)
                else max(1, attempts_per_tier)
            )
            if tier_idx > 0:
                self.db.update_session(
                    session.id,
                    gpu_tier=active_tier,
                    cu_rate_hourly=TIER_EST_RATE[active_tier],
                    status=SessionStatus.ALLOCATING,
                    status_detail=f"Switching to fallback GPU {active_tier.value}",
                )
                await self.emit_log(
                    session.id,
                    "allocate",
                    "warning",
                    f"Falling back to {active_tier.value} (est {TIER_EST_RATE[active_tier]:.2f} CU/hr)...",
                )

            attempt = 1
            while True:
                self.db.update_session(
                    session.id,
                    status=SessionStatus.ALLOCATING,
                    status_detail=f"Allocating {active_tier.value} runtime (attempt {attempt})",
                )
                await self.emit_log(
                    session.id,
                    "allocate",
                    "info",
                    f"Allocating {active_tier.value} session '{session.colab_session_name}' (attempt #{attempt})...",
                )
                try:
                    info = await self.provider.create_session(
                        session.colab_session_name, active_tier
                    )
                    return info.actual_gpu
                except ColabAllocationError as exc:
                    if not exc.retryable or attempt >= max_attempts:
                        if not is_last_tier:
                            await self.emit_log(
                                session.id,
                                "allocate",
                                "warning",
                                f"{active_tier.value} unavailable ({exc.reason}); trying next fallback GPU.",
                            )
                            break
                        raise
                    idx = min(attempt - 1, len(self.capacity_backoff_sec) - 1)
                    base_delay = self.capacity_backoff_sec[idx]
                    jitter = random.randint(-4, 4) if base_delay >= 30 else 0
                    delay = max(1, base_delay + jitter)
                    self.db.update_session(
                        session.id,
                        status=SessionStatus.WAITING_CAPACITY,
                        status_detail=f"{active_tier.value} busy; retrying in {delay}s (#{attempt})",
                    )
                    await self.emit_log(
                        session.id,
                        "allocate",
                        "warning",
                        f"{exc} — waiting {delay}s before retry #{attempt + 1}",
                    )
                    attempt += 1
                    await asyncio.sleep(delay)

        raise ColabAllocationError(
            "Exhausted all requested GPU tiers.",
            retryable=False,
            reason="ALL_TIERS_EXHAUSTED",
        )

    async def _run_llm_lifecycle(
        self,
        session_id: str,
        model: ModelRecord,
        *,
        save_to_drive: bool,
        fallback_gpu_tiers: list[GpuTier] | None = None,
    ) -> None:
        session = self.db.get_session(session_id)
        if session is None:
            return
        try:
            actual_gpu = await self._allocate_with_retry(
                session, fallback_gpu_tiers=fallback_gpu_tiers
            )
            self.safety_guard.arm_session(
                session_id,
                session.colab_session_name,
                session.max_duration_min,
            )
            now = utc_now_iso()
            self.db.update_session(
                session_id,
                actual_gpu=actual_gpu,
                started_at=now,
                last_activity_at=now,
                status=SessionStatus.PREPARING,
                status_detail="Preparing engine, weights, and server",
            )
            await self.emit_log(
                session_id,
                "prepare",
                "info",
                f"Runtime ready ({actual_gpu or session.gpu_tier.value}). Launching {model.engine.value}...",
            )

            runner = get_engine_runner(model.engine)
            use_drive = session.storage_policy == StoragePolicy.DRIVE_CACHED
            script = runner.build_launch_script(
                model=model,
                context_length=session.context_length,
                remote_port=session.remote_port,
                use_drive_cache=use_drive,
                save_to_drive=use_drive and save_to_drive,
                drive_helpers_sh=self.vault.build_remote_sync_helpers(),
                hf_token=self.settings.hf_token,
            )

            self.db.update_session(
                session_id,
                status=SessionStatus.LOADING,
                status_detail=f"Loading {model.slug} into VRAM",
            )
            exec_res = await self.provider.run_remote_script(
                session.colab_session_name,
                script,
                on_log=lambda ph, lvl, msg: self.emit_log(session_id, ph, lvl, msg),
                phase="engine",
            )
            if exec_res.returncode != 0:
                if exec_res.returncode == 255:
                    raise ColabError(
                        "Remote startup failed with exit code 255 "
                        "(SSH connection to Colab runtime closed and could not re-attach — "
                        "the Colab VM may have been preempted, ran out of RAM/VRAM, or lost its proxy tunnel)"
                    )
                raise ColabError(f"Remote startup failed with exit code {exec_res.returncode}")

            if exec_res.detected_gpu:
                self.db.update_session(session_id, actual_gpu=exec_res.detected_gpu)

            await self.emit_log(
                session_id,
                "tunnel",
                "info",
                f"Opening SSH tunnel 127.0.0.1:{session.local_port} -> remote:{session.remote_port}...",
            )
            healthy = await self.tunnel.start(
                session.colab_session_name,
                model.slug,
                remote_port=session.remote_port,
                health_path=runner.health_path,
                wait_timeout=30.0,
            )
            if not healthy:
                raise ColabError(
                    f"SSH tunnel opened but {runner.health_path} did not return 200 OK in time."
                )

            ready_now = utc_now_iso()
            self.db.update_session(
                session_id,
                status=SessionStatus.RUNNING,
                status_detail="Online and serving requests",
                tunnel_healthy=True,
                ready_at=ready_now,
                last_activity_at=ready_now,
            )
            if self.provider.is_mock and use_drive and save_to_drive:
                self.vault.mark_mock_cached(model.slug, model.size_gb)
            self.invalidate_usage_cache()
            self.vault.invalidate_cache()

            usage = await self.provider.get_usage()
            if usage.rate_hourly > 0:
                self.db.update_session(session_id, cu_rate_hourly=usage.rate_hourly)
            self.db.record_cu_snapshot(
                session_id=session_id,
                balance=usage.balance,
                rate_hourly=usage.rate_hourly,
                note=f"Session {session_id} running ({model.slug})",
            )
            await self.emit_log(
                session_id,
                "ready",
                "info",
                f"Model {model.slug} is LIVE at {self.settings.local_gateway_base_url}",
            )
        except asyncio.CancelledError:
            await self.emit_log(session_id, "stop", "warning", "Startup task cancelled.")
            raise
        except Exception as exc:
            await self.emit_log(session_id, "error", "error", str(exc))
            self.db.update_session(
                session_id,
                status=SessionStatus.FAILED,
                status_detail="Startup failed; cleaning up Colab session",
                error_message=str(exc),
                tunnel_healthy=False,
                stopped_at=utc_now_iso(),
            )
            with suppress(Exception):
                await self.tunnel.stop()
            with suppress(Exception):
                await self.provider.stop_session(session.colab_session_name)
            self.safety_guard.disarm_session(session_id)
            self.invalidate_usage_cache()
            self.vault.invalidate_cache()

    async def _run_prep_lifecycle(self, session_id: str, model: ModelRecord) -> None:
        session = self.db.get_session(session_id)
        if session is None:
            return
        try:
            actual_gpu = await self._allocate_with_retry(session)
            self.db.update_session(
                session_id,
                actual_gpu=actual_gpu,
                started_at=utc_now_iso(),
                status=SessionStatus.PREPARING,
                status_detail=f"Downloading & caching {model.slug} to Google Drive",
            )
            script = self.prep_worker.build_prep_script(model)
            res = await self.provider.run_remote_script(
                session.colab_session_name,
                script,
                on_log=lambda ph, lvl, msg: self.emit_log(session_id, ph, lvl, msg),
                phase="prep",
            )
            if res.returncode != 0:
                if res.returncode == 255:
                    raise ColabError(
                        "CPU prep script exited with code 255 "
                        "(SSH connection to Colab runtime closed and could not re-attach)"
                    )
                raise ColabError(f"CPU prep script exited with code {res.returncode}")

            if self.provider.is_mock:
                self.vault.mark_mock_cached(model.slug, model.size_gb)
            else:
                self.vault.invalidate_cache()
                await self.vault.refresh_artifacts(force=True)

            self.db.update_session(
                session_id,
                status=SessionStatus.STOPPED,
                status_detail="Cached to Google Drive; CPU runtime stopped",
                stopped_at=utc_now_iso(),
            )
            await self.emit_log(
                session_id, "prep", "info", f"Finished caching {model.slug} to Drive Vault."
            )
        except asyncio.CancelledError:
            await self.emit_log(session_id, "prep", "warning", "Prep task cancelled.")
            raise
        except Exception as exc:
            await self.emit_log(session_id, "error", "error", str(exc))
            self.db.update_session(
                session_id,
                status=SessionStatus.FAILED,
                status_detail="Prep job failed",
                error_message=str(exc),
                stopped_at=utc_now_iso(),
            )
        finally:
            with suppress(Exception):
                await self.provider.stop_session(session.colab_session_name)
            self.invalidate_usage_cache()
            self.vault.invalidate_cache()

    async def update_lifecycle(self, session_id: str, req: UpdateLifecycleRequest) -> SessionRecord:
        """Update keep-running / idle-auto-stop / CU cap settings on an active session."""
        session = self.db.get_session(session_id)
        if session is None:
            raise OrchestratorError(f"Session not found: {session_id}")
        patch: dict[str, object] = {}
        if req.lifecycle_mode is not None:
            patch["lifecycle_mode"] = req.lifecycle_mode
        if req.idle_timeout_min is not None:
            patch["idle_timeout_min"] = req.idle_timeout_min
        if req.max_duration_min is not None:
            patch["max_duration_min"] = req.max_duration_min
        if req.cu_budget_cap is not None:
            patch["cu_budget_cap"] = req.cu_budget_cap
        updated = self.db.update_session(session_id, **patch)
        assert updated is not None
        if req.max_duration_min is not None and updated.status in (
            SessionStatus.PREPARING,
            SessionStatus.LOADING,
            SessionStatus.RUNNING,
        ):
            self.safety_guard.arm_session(
                session_id,
                updated.colab_session_name,
                updated.max_duration_min,
            )
        await self.emit_log(
            session_id,
            "lifecycle",
            "info",
            f"Updated policy: mode={updated.lifecycle_mode.value}, "
            f"idle={updated.idle_timeout_min}m, max={updated.max_duration_min}m, cap={updated.cu_budget_cap} CU",
        )
        return updated

    async def save_active_model_to_drive(self, session_id: str) -> SessionRecord:
        """Push an ephemerally downloaded model on a running GPU VM into Drive Vault."""
        session = self.db.get_session(session_id)
        if session is None or session.status != SessionStatus.RUNNING:
            raise OrchestratorError("Session must be running to save weights to Google Drive.")
        model = self.db.get_model(session.model_slug)
        if model is None:
            raise OrchestratorError(f"Model not found: {session.model_slug}")

        helpers = self.vault.build_remote_sync_helpers()
        model_dir_q = shlex.quote(f"/content/models/{model.slug}")
        script = f"""#!/usr/bin/env bash
set -euo pipefail
{helpers}
echo "[drive] Pushing {model.slug} to Google Drive Vault..."
colabby_drive_push {model_dir_q} "models/{model.slug}"
echo "[drive] Saved {model.slug} to Google Drive."
""".strip()
        res = await self.provider.run_remote_script(
            session.colab_session_name,
            script,
            on_log=lambda ph, lvl, msg: self.emit_log(session_id, ph, lvl, msg),
            phase="drive",
        )
        if res.returncode != 0:
            raise OrchestratorError(f"Failed saving model to Drive (exit {res.returncode})")

        if self.provider.is_mock:
            self.vault.mark_mock_cached(model.slug, model.size_gb)
        else:
            self.vault.invalidate_cache()
            await self.vault.refresh_artifacts(force=True)

        updated = self.db.update_session(session_id, storage_policy=StoragePolicy.DRIVE_CACHED)
        assert updated is not None
        return updated

    def record_activity(self, session_id: str) -> None:
        """Record real inference traffic on `session_id` to reset idle timer."""
        self.db.increment_session_activity(session_id)

    async def stop_session(
        self, session_id: str, *, reason: str = "User requested stop"
    ) -> SessionRecord:
        """Stop tunnel, terminate Colab session, and verify billing rate drops."""
        session = self.db.get_session(session_id)
        if session is None:
            raise OrchestratorError(f"Session not found: {session_id}")

        self.db.update_session(session_id, status=SessionStatus.STOPPING, status_detail=reason)
        await self.emit_log(session_id, "stop", "info", f"Stopping session: {reason}")

        task = self._tasks.pop(session_id, None)
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

        if session.kind in (SessionKind.LLM, SessionKind.MEDIA):
            await self.tunnel.stop()

        await self.provider.stop_session(session.colab_session_name)
        self.safety_guard.disarm_session(session_id)
        self.invalidate_usage_cache()

        cu_spent = session.cu_spent_est
        if session.started_at:
            started_dt = datetime.fromisoformat(session.started_at)
            elapsed_hr = max(
                0.0, (datetime.now(timezone.utc) - started_dt).total_seconds() / 3600.0
            )
            cu_spent = round(elapsed_hr * session.cu_rate_hourly, 4)

        usage = await self.provider.get_usage()
        self.db.record_cu_snapshot(
            session_id=session_id,
            balance=usage.balance,
            rate_hourly=usage.rate_hourly,
            note=f"Stopped ({reason})",
        )
        updated = self.db.update_session(
            session_id,
            status=SessionStatus.STOPPED,
            status_detail=reason,
            tunnel_healthy=False,
            cu_spent_est=cu_spent,
            stopped_at=utc_now_iso(),
        )
        assert updated is not None
        await self.emit_log(
            session_id,
            "stop",
            "info",
            f"Stopped cleanly. Current burn rate: {usage.rate_hourly:.2f} CU/hr",
        )
        return updated

    async def emergency_kill_all(self) -> dict[str, object]:
        """Kill all tunnels, stop all DB and live Colab sessions, and verify 0.00 CU/hr."""
        await self.tunnel.stop()
        stopped_ids: list[str] = []
        for sess in self.db.get_active_sessions():
            await self.stop_session(sess.id, reason="Emergency Kill All")
            stopped_ids.append(sess.id)

        for live in await self.provider.list_sessions():
            with suppress(Exception):
                await self.provider.stop_session(live.name)

        self.safety_guard.disarm_all()
        remaining = await self.provider.list_sessions()
        usage = await self.provider.get_usage()
        self.invalidate_usage_cache()
        return {
            "stopped_session_ids": stopped_ids,
            "remaining_colab_sessions": len(remaining),
            "cu_balance": usage.balance,
            "cu_rate_hourly": usage.rate_hourly,
        }

    async def ensure_llm_ready(
        self, requested_model: str | None = None, *, timeout_sec: float = 420.0
    ) -> SessionRecord:
        """Ensure an LLM session is running (booting on demand when scale-from-zero is enabled)."""
        current = self.get_active_llm_session()
        if current is not None and current.status == SessionStatus.RUNNING:
            return current

        async with self._autostart_lock:
            session = self.get_active_llm_session()
            if session is None:
                slug = (requested_model or "").strip()
                target_model = self.db.get_model(slug) if slug else None
                if target_model is None or target_model.engine.value == "comfyui":
                    llm_models = [m for m in self.db.list_models() if m.engine.value != "comfyui"]
                    if not llm_models:
                        raise OrchestratorError("No LLM models found in catalog for auto-start.")
                    target_model = llm_models[0]
                session = await self.start_llm_session(
                    StartSessionRequest(
                        model_slug=target_model.slug,
                        lifecycle_mode=LifecycleMode.IDLE_AUTO_STOP,
                    )
                )

        deadline = time.monotonic() + timeout_sec
        poll_sec = 0.05 if self.provider.is_mock else 1.5
        while time.monotonic() < deadline:
            cur = self.db.get_session(session.id)
            if cur is None:
                raise OrchestratorError("Auto-started session disappeared.")
            if cur.status == SessionStatus.RUNNING:
                return cur
            if cur.status in (SessionStatus.FAILED, SessionStatus.STOPPED):
                raise OrchestratorError(
                    cur.error_message or cur.status_detail or "Auto-started GPU session failed."
                )
            await asyncio.sleep(poll_sec)
        raise OrchestratorError(f"Timed out waiting for auto-started session {session.id}.")

    async def reconcile_sessions(self, *, on_startup: bool = False) -> list[str]:
        """Reconcile SQLite session state against live Colab VMs and re-attach/clean orphans."""
        cleaned_ids: list[str] = []
        try:
            _, live_colab = await self.get_cached_usage_and_sessions(force=on_startup)
        except Exception:
            return cleaned_ids

        live_names = {s.name for s in live_colab}
        active_db = self.db.get_active_sessions()

        for sess in active_db:
            task = self._tasks.get(sess.id)
            has_live_task = task is not None and not task.done()

            if sess.status == SessionStatus.RUNNING:
                tunnel_proves_alive = (
                    sess.kind in (SessionKind.LLM, SessionKind.MEDIA)
                    and self.tunnel.active_session_name == sess.colab_session_name
                    and self.tunnel.healthy
                )
                if sess.colab_session_name not in live_names and not tunnel_proves_alive:
                    still_there = await self.provider.get_status(sess.colab_session_name)
                    if still_there is None:
                        if sess.kind in (SessionKind.LLM, SessionKind.MEDIA):
                            with suppress(Exception):
                                await self.tunnel.stop()
                        self.db.update_session(
                            sess.id,
                            status=SessionStatus.STOPPED,
                            status_detail="Remote Colab runtime disconnected or preempted",
                            tunnel_healthy=False,
                            stopped_at=utc_now_iso(),
                        )
                        cleaned_ids.append(sess.id)
                        continue
                if (
                    sess.kind in (SessionKind.LLM, SessionKind.MEDIA)
                    and not self.tunnel.healthy
                    and self.tunnel.active_session_name != sess.colab_session_name
                ):
                    runner = get_engine_runner(sess.engine)
                    reconnected = await self.tunnel.start(
                        sess.colab_session_name,
                        sess.model_slug,
                        remote_port=sess.remote_port,
                        health_path=runner.health_path,
                        wait_timeout=20.0,
                    )
                    self.db.update_session(sess.id, tunnel_healthy=reconnected)
                continue

            if on_startup or not has_live_task:
                if sess.colab_session_name in live_names:
                    with suppress(Exception):
                        await self.provider.stop_session(sess.colab_session_name)
                    self.invalidate_usage_cache()
                terminal = (
                    SessionStatus.STOPPED
                    if sess.status == SessionStatus.STOPPING
                    else SessionStatus.FAILED
                )
                reason = (
                    "Interrupted by server restart; runtime cleaned up"
                    if on_startup
                    else "Startup task exited unexpectedly; runtime cleaned up"
                )
                self.db.update_session(
                    sess.id,
                    status=terminal,
                    status_detail=reason,
                    error_message="" if terminal == SessionStatus.STOPPED else reason,
                    tunnel_healthy=False,
                    stopped_at=utc_now_iso(),
                )
                cleaned_ids.append(sess.id)

        known_active_names = {s.colab_session_name for s in self.db.get_active_sessions()}
        for live in live_colab:
            if live.name.startswith("colabby-") and live.name not in known_active_names:
                with suppress(Exception):
                    await self.provider.stop_session(live.name)
                self.invalidate_usage_cache()
                cleaned_ids.append(live.name)

        return cleaned_ids
