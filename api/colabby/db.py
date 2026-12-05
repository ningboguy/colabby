"""SQLite WAL repository with cross-process init lock and catalog seeding."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator
import yaml

from .schemas import (
    DriveArtifactRecord,
    EngineType,
    GpuTier,
    LifecycleMode,
    MediaJobRecord,
    MediaJobStatus,
    MediaKind,
    ModelRecord,
    SessionKind,
    SessionLogRecord,
    SessionRecord,
    SessionStatus,
    StoragePolicy,
)


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS models (
    slug TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    hf_repo TEXT NOT NULL,
    engine TEXT NOT NULL,
    recommended_gpu TEXT NOT NULL,
    size_gb REAL NOT NULL DEFAULT 0.0,
    min_vram_gb INTEGER NOT NULL DEFAULT 16,
    default_ctx INTEGER NOT NULL DEFAULT 32768,
    max_ctx INTEGER NOT NULL DEFAULT 131072,
    storage_policy TEXT NOT NULL DEFAULT 'drive_cached',
    description TEXT NOT NULL DEFAULT '',
    is_builtin INTEGER NOT NULL DEFAULT 0,
    engine_config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS drive_artifacts (
    slug TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    remote_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'not_cached',
    checksum TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    colab_session_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    model_slug TEXT NOT NULL,
    engine TEXT NOT NULL,
    gpu_tier TEXT NOT NULL,
    actual_gpu TEXT NOT NULL DEFAULT '',
    context_length INTEGER NOT NULL DEFAULT 32768,
    storage_policy TEXT NOT NULL DEFAULT 'drive_cached',
    lifecycle_mode TEXT NOT NULL DEFAULT 'idle_auto_stop',
    idle_timeout_min INTEGER NOT NULL DEFAULT 30,
    max_duration_min INTEGER NOT NULL DEFAULT 180,
    cu_budget_cap REAL NOT NULL DEFAULT 25.0,
    status TEXT NOT NULL,
    status_detail TEXT NOT NULL DEFAULT '',
    local_port INTEGER NOT NULL DEFAULT 18100,
    remote_port INTEGER NOT NULL DEFAULT 8090,
    tunnel_healthy INTEGER NOT NULL DEFAULT 0,
    cu_rate_hourly REAL NOT NULL DEFAULT 0.0,
    cu_spent_est REAL NOT NULL DEFAULT 0.0,
    request_count INTEGER NOT NULL DEFAULT 0,
    error_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    started_at TEXT,
    ready_at TEXT,
    last_activity_at TEXT,
    stopped_at TEXT
);

CREATE TABLE IF NOT EXISTS session_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    phase TEXT NOT NULL,
    level TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_session_logs_sid_id
ON session_logs (session_id, id);

CREATE TABLE IF NOT EXISTS cu_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    balance REAL NOT NULL,
    rate_hourly REAL NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS media_jobs (
    id TEXT PRIMARY KEY,
    session_id TEXT,
    workflow_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    model_slug TEXT NOT NULL,
    gpu_tier TEXT NOT NULL,
    run_once INTEGER NOT NULL DEFAULT 1,
    prompt TEXT NOT NULL DEFAULT '',
    negative_prompt TEXT NOT NULL DEFAULT '',
    params_json TEXT NOT NULL DEFAULT '{}',
    input_files_json TEXT NOT NULL DEFAULT '[]',
    output_files_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,
    progress_pct REAL NOT NULL DEFAULT 0.0,
    progress_detail TEXT NOT NULL DEFAULT '',
    seed INTEGER NOT NULL DEFAULT 0,
    elapsed_sec REAL NOT NULL DEFAULT 0.0,
    error_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_media_jobs_created
ON media_jobs (created_at DESC);

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS auth_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_auth_sessions_user
ON auth_sessions (user_id);
"""


class Database:
    """Thread-safe SQLite repository with WAL mode and cross-process init locking."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Context manager yielding an auto-committed/rolled-back SQLite connection."""
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        lock_path = self.db_path.parent / ".db.init.lock"
        with lock_path.open("w", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                with self.connection() as conn:
                    conn.executescript(SCHEMA_SQL)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def seed_catalog(self, catalog_path: Path) -> int:
        """Seed built-in models from YAML catalog without overwriting user edits."""
        if not catalog_path.exists():
            return 0
        raw = yaml.safe_load(catalog_path.read_text(encoding="utf-8")) or {}
        items = raw.get("models") or []
        now = utc_now_iso()
        inserted = 0
        with self.connection() as conn:
            for item in items:
                slug = str(item["slug"])
                existing = conn.execute(
                    "SELECT slug, is_builtin FROM models WHERE slug = ?",
                    (slug,),
                ).fetchone()
                if existing:
                    if existing["is_builtin"]:
                        conn.execute(
                            """
                            UPDATE models
                            SET recommended_gpu = ?, size_gb = ?, min_vram_gb = ?,
                                storage_policy = ?, default_ctx = ?, engine_config_json = ?
                            WHERE slug = ?
                            """,
                            (
                                str(item["recommended_gpu"]),
                                float(item.get("size_gb", 0.0)),
                                int(item.get("min_vram_gb", 16)),
                                str(item.get("storage_policy", "drive_cached")),
                                int(item.get("default_ctx", 32768)),
                                json.dumps(item.get("engine_config") or {}),
                                slug,
                            ),
                        )
                    continue
                conn.execute(
                    """
                    INSERT INTO models (
                        slug, name, hf_repo, engine, recommended_gpu,
                        size_gb, min_vram_gb, default_ctx, max_ctx,
                        storage_policy, description, is_builtin,
                        engine_config_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        slug,
                        str(item["name"]),
                        str(item["hf_repo"]),
                        str(item["engine"]),
                        str(item["recommended_gpu"]),
                        float(item.get("size_gb", 0.0)),
                        int(item.get("min_vram_gb", 16)),
                        int(item.get("default_ctx", 32768)),
                        int(item.get("max_ctx", 131072)),
                        str(item.get("storage_policy", "drive_cached")),
                        str(item.get("description", "")),
                        json.dumps(item.get("engine_config") or {}),
                        now,
                    ),
                )
                inserted += 1
        return inserted

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> ModelRecord:
        drive_status = (
            str(row["drive_status"] or "not_cached")
            if "drive_status" in row.keys()
            else "not_cached"
        )
        drive_size = int(row["drive_size_bytes"] or 0) if "drive_size_bytes" in row.keys() else 0
        return ModelRecord(
            slug=str(row["slug"]),
            name=str(row["name"]),
            hf_repo=str(row["hf_repo"]),
            engine=EngineType(str(row["engine"])),
            recommended_gpu=GpuTier(str(row["recommended_gpu"])),
            size_gb=float(row["size_gb"]),
            min_vram_gb=int(row["min_vram_gb"]),
            default_ctx=int(row["default_ctx"]),
            max_ctx=int(row["max_ctx"]),
            storage_policy=StoragePolicy(str(row["storage_policy"])),
            description=str(row["description"]),
            is_builtin=bool(row["is_builtin"]),
            engine_config=json.loads(str(row["engine_config_json"] or "{}")),
            drive_cached=(drive_status == "cached"),
            drive_size_bytes=drive_size,
            drive_status=drive_status,
            created_at=str(row["created_at"]),
        )

    def list_models(self) -> list[ModelRecord]:
        """List all catalog models joined with Drive Vault cache status."""
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT m.*, d.status AS drive_status, d.size_bytes AS drive_size_bytes
                FROM models m
                LEFT JOIN drive_artifacts d ON d.slug = m.slug
                ORDER BY m.is_builtin DESC, m.created_at ASC
                """
            ).fetchall()
        return [self._row_to_model(r) for r in rows]

    def get_model(self, slug: str) -> ModelRecord | None:
        """Fetch a single model by slug."""
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT m.*, d.status AS drive_status, d.size_bytes AS drive_size_bytes
                FROM models m
                LEFT JOIN drive_artifacts d ON d.slug = m.slug
                WHERE m.slug = ?
                """,
                (slug,),
            ).fetchone()
        return self._row_to_model(row) if row else None

    def upsert_custom_model(self, data: dict[str, Any]) -> ModelRecord:
        """Create or update a user-added Hugging Face model."""
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO models (
                    slug, name, hf_repo, engine, recommended_gpu,
                    size_gb, min_vram_gb, default_ctx, max_ctx,
                    storage_policy, description, is_builtin,
                    engine_config_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(slug) DO UPDATE SET
                    name = excluded.name,
                    hf_repo = excluded.hf_repo,
                    engine = excluded.engine,
                    recommended_gpu = excluded.recommended_gpu,
                    size_gb = excluded.size_gb,
                    min_vram_gb = excluded.min_vram_gb,
                    default_ctx = excluded.default_ctx,
                    max_ctx = excluded.max_ctx,
                    storage_policy = excluded.storage_policy,
                    description = excluded.description,
                    engine_config_json = excluded.engine_config_json
                """,
                (
                    data["slug"],
                    data["name"],
                    data["hf_repo"],
                    str(data["engine"]),
                    str(data["recommended_gpu"]),
                    float(data["size_gb"]),
                    int(data["min_vram_gb"]),
                    int(data["default_ctx"]),
                    int(data["max_ctx"]),
                    str(data["storage_policy"]),
                    str(data.get("description", "")),
                    json.dumps(data.get("engine_config") or {}),
                    now,
                ),
            )
        model = self.get_model(data["slug"])
        assert model is not None
        return model

    def delete_custom_model(self, slug: str) -> bool:
        """Delete a non-builtin model from the catalog."""
        with self.connection() as conn:
            cur = conn.execute(
                "DELETE FROM models WHERE slug = ? AND is_builtin = 0",
                (slug,),
            )
            return cur.rowcount > 0

    def upsert_drive_artifact(
        self,
        *,
        slug: str,
        kind: str,
        remote_path: str,
        size_bytes: int,
        status: str,
        checksum: str = "",
    ) -> DriveArtifactRecord:
        """Insert or update a cached artifact record in the Drive Vault table."""
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO drive_artifacts (slug, kind, remote_path, size_bytes, status, checksum, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(slug) DO UPDATE SET
                    kind = excluded.kind,
                    remote_path = excluded.remote_path,
                    size_bytes = excluded.size_bytes,
                    status = excluded.status,
                    checksum = excluded.checksum,
                    updated_at = excluded.updated_at
                """,
                (slug, kind, remote_path, size_bytes, status, checksum, now),
            )
        return DriveArtifactRecord(
            slug=slug,
            kind=kind,
            remote_path=remote_path,
            size_bytes=size_bytes,
            status=status,
            checksum=checksum,
            updated_at=now,
        )

    def list_drive_artifacts(self) -> list[DriveArtifactRecord]:
        """List all recorded Drive Vault artifacts."""
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM drive_artifacts ORDER BY updated_at DESC").fetchall()
        return [
            DriveArtifactRecord(
                slug=str(r["slug"]),
                kind=str(r["kind"]),
                remote_path=str(r["remote_path"]),
                size_bytes=int(r["size_bytes"]),
                status=str(r["status"]),
                checksum=str(r["checksum"]),
                updated_at=str(r["updated_at"]),
            )
            for r in rows
        ]

    def delete_drive_artifact(self, slug: str) -> bool:
        """Remove a Drive artifact record."""
        with self.connection() as conn:
            cur = conn.execute("DELETE FROM drive_artifacts WHERE slug = ?", (slug,))
            return cur.rowcount > 0

    def prune_drive_artifacts(self, keep_slugs: set[str]) -> int:
        """Remove cached Drive artifact rows whose slugs no longer exist on the remote."""
        with self.connection() as conn:
            if not keep_slugs:
                cur = conn.execute("DELETE FROM drive_artifacts WHERE status = 'cached'")
                return cur.rowcount
            placeholders = ", ".join("?" for _ in keep_slugs)
            cur = conn.execute(
                f"DELETE FROM drive_artifacts WHERE status = 'cached' AND slug NOT IN ({placeholders})",
                tuple(keep_slugs),
            )
            return cur.rowcount

    def get_setting(self, key: str, default: Any = None) -> Any:
        """Fetch a persisted JSON setting by key, or return `default`."""
        with self.connection() as conn:
            row = conn.execute("SELECT value_json FROM settings WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(str(row["value_json"]))
        except ValueError:
            return default

    def set_setting(self, key: str, value: Any) -> None:
        """Persist a JSON-serializable setting value."""
        now = utc_now_iso()
        payload = json.dumps(value)
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, payload, now),
            )

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            id=str(row["id"]),
            colab_session_name=str(row["colab_session_name"]),
            kind=SessionKind(str(row["kind"])),
            model_slug=str(row["model_slug"]),
            engine=EngineType(str(row["engine"])),
            gpu_tier=GpuTier(str(row["gpu_tier"])),
            actual_gpu=str(row["actual_gpu"] or ""),
            context_length=int(row["context_length"]),
            storage_policy=StoragePolicy(str(row["storage_policy"])),
            lifecycle_mode=LifecycleMode(str(row["lifecycle_mode"])),
            idle_timeout_min=int(row["idle_timeout_min"]),
            max_duration_min=int(row["max_duration_min"]),
            cu_budget_cap=float(row["cu_budget_cap"]),
            status=SessionStatus(str(row["status"])),
            status_detail=str(row["status_detail"] or ""),
            local_port=int(row["local_port"]),
            remote_port=int(row["remote_port"]),
            tunnel_healthy=bool(row["tunnel_healthy"]),
            cu_rate_hourly=float(row["cu_rate_hourly"]),
            cu_spent_est=float(row["cu_spent_est"]),
            request_count=int(row["request_count"]),
            error_message=str(row["error_message"] or ""),
            created_at=str(row["created_at"]),
            started_at=row["started_at"],
            ready_at=row["ready_at"],
            last_activity_at=row["last_activity_at"],
            stopped_at=row["stopped_at"],
        )

    def create_session(self, record: SessionRecord) -> SessionRecord:
        """Persist a newly created session."""
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    id, colab_session_name, kind, model_slug, engine, gpu_tier,
                    actual_gpu, context_length, storage_policy, lifecycle_mode,
                    idle_timeout_min, max_duration_min, cu_budget_cap, status,
                    status_detail, local_port, remote_port, tunnel_healthy,
                    cu_rate_hourly, cu_spent_est, request_count, error_message,
                    created_at, started_at, ready_at, last_activity_at, stopped_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.colab_session_name,
                    record.kind.value,
                    record.model_slug,
                    record.engine.value,
                    record.gpu_tier.value,
                    record.actual_gpu,
                    record.context_length,
                    record.storage_policy.value,
                    record.lifecycle_mode.value,
                    record.idle_timeout_min,
                    record.max_duration_min,
                    record.cu_budget_cap,
                    record.status.value,
                    record.status_detail,
                    record.local_port,
                    record.remote_port,
                    int(record.tunnel_healthy),
                    record.cu_rate_hourly,
                    record.cu_spent_est,
                    record.request_count,
                    record.error_message,
                    record.created_at,
                    record.started_at,
                    record.ready_at,
                    record.last_activity_at,
                    record.stopped_at,
                ),
            )
        return record

    def update_session(self, session_id: str, **fields: Any) -> SessionRecord | None:
        """Patch arbitrary columns on a session row."""
        if not fields:
            return self.get_session(session_id)
        normalized: dict[str, Any] = {}
        for k, v in fields.items():
            if isinstance(v, bool) and k == "tunnel_healthy":
                normalized[k] = int(v)
            elif hasattr(v, "value"):
                normalized[k] = v.value
            else:
                normalized[k] = v
        assignments = ", ".join(f"{k} = ?" for k in normalized)
        values = list(normalized.values()) + [session_id]
        with self.connection() as conn:
            conn.execute(f"UPDATE sessions SET {assignments} WHERE id = ?", values)
        return self.get_session(session_id)

    def get_session(self, session_id: str) -> SessionRecord | None:
        """Fetch a session by ID."""
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return self._row_to_session(row) if row else None

    def list_sessions(self, limit: int = 50) -> list[SessionRecord]:
        """List recent sessions ordered newest-first."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_session(r) for r in rows]

    def get_active_sessions(self, kind: SessionKind | None = None) -> list[SessionRecord]:
        """Return sessions that are not in a terminal stopped/failed state."""
        terminal = (SessionStatus.STOPPED.value, SessionStatus.FAILED.value)
        with self.connection() as conn:
            if kind is None:
                rows = conn.execute(
                    "SELECT * FROM sessions WHERE status NOT IN (?, ?) ORDER BY created_at DESC",
                    terminal,
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM sessions
                    WHERE kind = ? AND status NOT IN (?, ?)
                    ORDER BY created_at DESC
                    """,
                    (kind.value, terminal[0], terminal[1]),
                ).fetchall()
        return [self._row_to_session(r) for r in rows]

    def increment_session_activity(self, session_id: str) -> None:
        """Bump request_count and update last_activity_at atomically."""
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET request_count = request_count + 1,
                    last_activity_at = ?
                WHERE id = ?
                """,
                (now, session_id),
            )

    def append_log(self, session_id: str, phase: str, level: str, message: str) -> SessionLogRecord:
        """Insert a session log line and return the persisted record."""
        now = utc_now_iso()
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO session_logs (session_id, phase, level, message, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, phase, level, message, now),
            )
            log_id = int(cur.lastrowid or 0)
        return SessionLogRecord(
            id=log_id,
            session_id=session_id,
            phase=phase,
            level=level,
            message=message,
            created_at=now,
        )

    def get_logs(
        self, session_id: str, after_id: int = 0, limit: int = 500
    ) -> list[SessionLogRecord]:
        """Fetch session log lines with id > after_id."""
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM session_logs
                WHERE session_id = ? AND id > ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (session_id, after_id, limit),
            ).fetchall()
        return [
            SessionLogRecord(
                id=int(r["id"]),
                session_id=str(r["session_id"]),
                phase=str(r["phase"]),
                level=str(r["level"]),
                message=str(r["message"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def record_cu_snapshot(
        self,
        *,
        balance: float,
        rate_hourly: float,
        session_id: str | None = None,
        note: str = "",
    ) -> None:
        """Persist a Compute Unit usage observation."""
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO cu_snapshots (session_id, balance, rate_hourly, note, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, balance, rate_hourly, note, utc_now_iso()),
            )

    def list_cu_snapshots(self, limit: int = 100) -> list[dict[str, Any]]:
        """List recent CU usage snapshots."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM cu_snapshots ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _row_to_media_job(row: sqlite3.Row) -> MediaJobRecord:
        return MediaJobRecord(
            id=str(row["id"]),
            session_id=row["session_id"],
            workflow_id=str(row["workflow_id"]),
            kind=MediaKind(str(row["kind"])),
            model_slug=str(row["model_slug"]),
            gpu_tier=GpuTier(str(row["gpu_tier"])),
            run_once=bool(row["run_once"]),
            prompt=str(row["prompt"] or ""),
            negative_prompt=str(row["negative_prompt"] or ""),
            params=json.loads(str(row["params_json"] or "{}")),
            input_files=json.loads(str(row["input_files_json"] or "[]")),
            output_files=json.loads(str(row["output_files_json"] or "[]")),
            status=MediaJobStatus(str(row["status"])),
            progress_pct=float(row["progress_pct"] or 0.0),
            progress_detail=str(row["progress_detail"] or ""),
            seed=int(row["seed"] or 0),
            elapsed_sec=float(row["elapsed_sec"] or 0.0),
            error_message=str(row["error_message"] or ""),
            created_at=str(row["created_at"]),
            started_at=row["started_at"],
            completed_at=row["completed_at"],
        )

    def create_media_job(self, record: MediaJobRecord) -> MediaJobRecord:
        """Persist a newly created media generation job."""
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO media_jobs (
                    id, session_id, workflow_id, kind, model_slug, gpu_tier, run_once,
                    prompt, negative_prompt, params_json, input_files_json, output_files_json,
                    status, progress_pct, progress_detail, seed, elapsed_sec, error_message,
                    created_at, started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.session_id,
                    record.workflow_id,
                    record.kind.value,
                    record.model_slug,
                    record.gpu_tier.value,
                    int(record.run_once),
                    record.prompt,
                    record.negative_prompt,
                    json.dumps(record.params),
                    json.dumps(record.input_files),
                    json.dumps(record.output_files),
                    record.status.value,
                    record.progress_pct,
                    record.progress_detail,
                    record.seed,
                    record.elapsed_sec,
                    record.error_message,
                    record.created_at,
                    record.started_at,
                    record.completed_at,
                ),
            )
        return record

    def update_media_job(self, job_id: str, **fields: Any) -> MediaJobRecord | None:
        """Patch arbitrary columns on a media_jobs row."""
        if not fields:
            return self.get_media_job(job_id)
        normalized: dict[str, Any] = {}
        for k, v in fields.items():
            if k == "run_once" and isinstance(v, bool):
                normalized[k] = int(v)
            elif k == "params":
                normalized["params_json"] = json.dumps(v)
            elif k == "input_files":
                normalized["input_files_json"] = json.dumps(v)
            elif k == "output_files":
                normalized["output_files_json"] = json.dumps(v)
            elif hasattr(v, "value"):
                normalized[k] = v.value
            else:
                normalized[k] = v
        assignments = ", ".join(f"{k} = ?" for k in normalized)
        values = list(normalized.values()) + [job_id]
        with self.connection() as conn:
            conn.execute(f"UPDATE media_jobs SET {assignments} WHERE id = ?", values)
        return self.get_media_job(job_id)

    def get_media_job(self, job_id: str) -> MediaJobRecord | None:
        """Fetch a media generation job by ID."""
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM media_jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_media_job(row) if row else None

    def list_media_jobs(self, limit: int = 50) -> list[MediaJobRecord]:
        """List recent media jobs ordered newest-first."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM media_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_media_job(r) for r in rows]

    def get_queued_media_jobs(self) -> list[MediaJobRecord]:
        """Return queued media jobs in FIFO order."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM media_jobs WHERE status = ? ORDER BY created_at ASC",
                (MediaJobStatus.QUEUED.value,),
            ).fetchall()
        return [self._row_to_media_job(r) for r in rows]

    def delete_media_job(self, job_id: str) -> bool:
        """Delete a media job row by ID."""
        with self.connection() as conn:
            cur = conn.execute("DELETE FROM media_jobs WHERE id = ?", (job_id,))
            return cur.rowcount > 0

    def count_users(self) -> int:
        """Return total number of registered local users."""
        with self.connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
        return int(row["cnt"]) if row else 0

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        """Fetch a user row by normalized lowercase username."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT id, username, password_hash, created_at FROM users WHERE lower(username) = lower(?)",
                (username,),
            ).fetchone()
        return dict(row) if row else None

    def create_first_user(
        self, *, user_id: str, username: str, password_hash: str
    ) -> dict[str, Any]:
        """Atomically register the initial user only if no users exist yet."""
        now = utc_now_iso()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
            if row and int(row["cnt"]) > 0:
                conn.rollback()
                raise ValueError("Registration is closed because an account already exists.")
            conn.execute(
                "INSERT INTO users (id, username, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (user_id, username, password_hash, now),
            )
            conn.commit()
            return {"id": user_id, "username": username, "created_at": now}
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def create_auth_session(self, *, token_hash: str, user_id: str, expires_at: str) -> None:
        """Persist a hashed browser login session token."""
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO auth_sessions (token_hash, user_id, expires_at, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (token_hash, user_id, expires_at, now),
            )

    def get_auth_session_user(self, token_hash: str, *, now_iso: str) -> dict[str, Any] | None:
        """Look up the user owning an active, non-expired session token hash."""
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.username, u.created_at, s.expires_at
                FROM auth_sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ? AND s.expires_at > ?
                """,
                (token_hash, now_iso),
            ).fetchone()
        if row is None:
            return None
        return {"id": str(row["id"]), "username": str(row["username"])}

    def delete_auth_session(self, token_hash: str) -> None:
        """Revoke a single browser login session."""
        with self.connection() as conn:
            conn.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,))

    def prune_expired_auth_sessions(self, *, now_iso: str) -> int:
        """Remove expired browser login sessions."""
        with self.connection() as conn:
            cur = conn.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (now_iso,))
            return cur.rowcount
