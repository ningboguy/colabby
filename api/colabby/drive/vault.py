"""Google Drive Vault backed by rclone (with 2 TB mock fallback for offline mode)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

from ..db import Database
from ..schemas import DriveArtifactRecord, DriveQuotaInfo

MOCK_TWO_TB_BYTES = 2 * 1024**4  # 2 TiB
_DEFAULT_CACHE_TTL_SEC = 60.0


class DriveError(Exception):
    """Error raised when Drive Vault operations fail."""


class DriveVault:
    """Manages cached models and prebuilt engine binaries on Google Drive."""

    def __init__(
        self,
        *,
        db: Database,
        rclone_bin: str,
        remote: str,
        root_folder: str,
        gpu_real_enabled: bool,
    ) -> None:
        self.db = db
        self.rclone_bin = rclone_bin
        self.remote = remote
        self.root_folder = root_folder.strip("/")
        self.gpu_real_enabled = gpu_real_enabled
        self.cache_ttl_sec = _DEFAULT_CACHE_TTL_SEC
        self._lock = asyncio.Lock()
        self._quota_cache: tuple[float, DriveQuotaInfo] | None = None
        self._artifacts_synced_at: float = 0.0

    def invalidate_cache(self) -> None:
        """Clear cached Drive quota and artifact sync timestamps."""
        self._quota_cache = None
        self._artifacts_synced_at = 0.0

    def is_rclone_available(self) -> bool:
        """Return True if rclone binary is installed."""
        return shutil.which(self.rclone_bin) is not None

    def find_rclone_conf(self) -> Path | None:
        """Locate local rclone.conf if present."""
        env_path = os.environ.get("RCLONE_CONFIG")
        candidates = [Path(env_path).expanduser()] if env_path else []
        candidates.append(Path("~/.config/rclone/rclone.conf").expanduser())
        for path in candidates:
            try:
                if path.is_file():
                    return path
            except OSError:
                continue
        return None

    async def _run_rclone(self, *args: str) -> tuple[int, str, str]:
        def _exec() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [self.rclone_bin, *args],
                capture_output=True,
                text=True,
                check=False,
            )

        try:
            proc = await asyncio.to_thread(_exec)
        except OSError as exc:
            raise DriveError(f"Failed executing '{self.rclone_bin}': {exc}") from exc
        return proc.returncode, proc.stdout, proc.stderr

    def _remote_base(self) -> str:
        return f"{self.remote}:{self.root_folder}"

    def _format_rclone_error(self, action: str, err: str) -> str:
        msg = err.strip()
        low = msg.lower()
        if "invalid_grant" in low or "couldn't fetch token" in low or "token expired" in low:
            return (
                f"rclone {action} failed: Google Drive OAuth token expired or revoked "
                f"(run 'rclone config reconnect {self.remote}:'). Detail: {msg}"
            )
        return f"rclone {action} failed: {msg}"

    async def get_quota(self, *, force: bool = False) -> DriveQuotaInfo:
        """Fetch Drive quota via `rclone about` (TTL-cached) or simulated 2 TB quota in mock mode."""
        if not self.gpu_real_enabled or not self.is_rclone_available():
            artifacts = self.db.list_drive_artifacts()
            used = sum(a.size_bytes for a in artifacts if a.status == "cached")
            return DriveQuotaInfo(
                total_bytes=MOCK_TWO_TB_BYTES,
                used_bytes=used,
                free_bytes=max(0, MOCK_TWO_TB_BYTES - used),
                remote=self.remote,
                root_path=self.root_folder,
                configured=self.find_rclone_conf() is not None,
                is_mock=True,
            )

        async with self._lock:
            now = time.monotonic()
            if (
                not force
                and self._quota_cache is not None
                and (now - self._quota_cache[0]) < self.cache_ttl_sec
            ):
                return self._quota_cache[1]

            rc, out, err = await self._run_rclone("about", f"{self.remote}:", "--json")
            if rc != 0:
                raise DriveError(self._format_rclone_error("about", err))
            payload = json.loads(out or "{}")
            total = int(payload.get("total") or MOCK_TWO_TB_BYTES)
            used = int(payload.get("used") or 0)
            free = int(payload.get("free") or max(0, total - used))
            info = DriveQuotaInfo(
                total_bytes=total,
                used_bytes=used,
                free_bytes=free,
                remote=self.remote,
                root_path=self.root_folder,
                configured=True,
                is_mock=False,
            )
            self._quota_cache = (time.monotonic(), info)
            return info

    async def refresh_artifacts(self, *, force: bool = False) -> list[DriveArtifactRecord]:
        """Sync DB artifact list using a single recursive `rclone lsjson -R` pass."""
        if not self.gpu_real_enabled or not self.is_rclone_available():
            return self.db.list_drive_artifacts()

        async with self._lock:
            now = time.monotonic()
            if not force and (now - self._artifacts_synced_at) < self.cache_ttl_sec:
                return self.db.list_drive_artifacts()

            rc, out, err = await self._run_rclone(
                "lsjson",
                self._remote_base(),
                "-R",
                "--files-only",
            )
            kind_by_subdir = {"models": "model", "bins": "bin", "drafters": "drafter"}
            totals: dict[tuple[str, str], int] = {}

            if rc == 0 and out.strip():
                entries = json.loads(out)
                for item in entries:
                    if not isinstance(item, dict):
                        continue
                    rel_path = str(item.get("Path") or "").strip("/")
                    parts = [p for p in rel_path.split("/") if p]
                    if len(parts) < 2:
                        continue
                    subdir, slug = parts[0], parts[1]
                    if subdir not in kind_by_subdir or not slug:
                        continue
                    size_val = int(item.get("Size") or 0)
                    key = (subdir, slug)
                    totals[key] = totals.get(key, 0) + max(0, size_val)
            elif rc != 0:
                err_low = err.lower()
                if "directory not found" not in err_low and "not found" not in err_low:
                    raise DriveError(self._format_rclone_error("lsjson", err))

            seen_slugs: set[str] = set()
            for (subdir, slug), size_bytes in totals.items():
                seen_slugs.add(slug)
                self.db.upsert_drive_artifact(
                    slug=slug,
                    kind=kind_by_subdir[subdir],
                    remote_path=f"{self._remote_base()}/{subdir}/{slug}",
                    size_bytes=size_bytes,
                    status="cached",
                )
            self.db.prune_drive_artifacts(seen_slugs)
            self._artifacts_synced_at = time.monotonic()
            return self.db.list_drive_artifacts()

    async def delete_artifact(self, slug: str) -> bool:
        """Delete a cached model or artifact from Google Drive and SQLite."""
        if self.gpu_real_enabled and self.is_rclone_available():
            for subdir in ("models", "bins", "drafters"):
                await self._run_rclone("purge", f"{self._remote_base()}/{subdir}/{slug}")
        self.invalidate_cache()
        return self.db.delete_drive_artifact(slug)

    def mark_mock_cached(
        self, slug: str, size_gb: float, *, kind: str = "model"
    ) -> DriveArtifactRecord:
        """Record a cached Drive artifact in mock/offline mode."""
        size_bytes = int(max(0.1, size_gb) * (1024**3))
        subdir = "models" if kind == "model" else f"{kind}s"
        return self.db.upsert_drive_artifact(
            slug=slug,
            kind=kind,
            remote_path=f"{self._remote_base()}/{subdir}/{slug}",
            size_bytes=size_bytes,
            status="cached",
            checksum="mock-sha256",
        )

    def build_remote_sync_helpers(self) -> str:
        """Generate bash helper functions for rclone pull/push inside Colab runtimes.

        Note: Never log the base64-encoded rclone config.
        """
        conf_b64 = ""
        if self.gpu_real_enabled:
            conf_path = self.find_rclone_conf()
            if conf_path is not None:
                try:
                    conf_b64 = base64.b64encode(conf_path.read_bytes()).decode("ascii")
                except OSError:
                    conf_b64 = ""

        remote_base = shlex.quote(self._remote_base())
        conf_b64_q = shlex.quote(conf_b64)
        auth_warn_q = shlex.quote(
            f"[drive] Warning: Google Drive token expired or invalid; "
            f"run 'rclone config reconnect {self.remote}:' on host. Skipping Drive cache."
        )
        return f"""
colabby_rclone_setup() {{
  if ! command -v rclone >/dev/null 2>&1; then
    curl -fsSL https://rclone.org/install.sh | bash >/tmp/colabby-rclone-install.log 2>&1
  fi
  mkdir -p /root/.config/rclone
  if [ -n {conf_b64_q} ]; then
    printf '%s' {conf_b64_q} | base64 -d > /root/.config/rclone/rclone.conf
    chmod 600 /root/.config/rclone/rclone.conf
  fi
}}

colabby_drive_exists() {{
  local subpath="$1"
  colabby_rclone_setup
  local out="" err_file=""
  err_file="$(mktemp /tmp/colabby-rclone-err.XXXXXX)"
  out="$((rclone lsf {remote_base}/"$subpath" --max-depth 1 2>"$err_file" || true) | head -n1)"
  if [ -z "$out" ] && grep -qiE "invalid_grant|couldn't fetch token|token expired" "$err_file" 2>/dev/null; then
    if [ -z "${{COLABBY_DRIVE_AUTH_WARNED:-}}" ]; then
      COLABBY_DRIVE_AUTH_WARNED=1
      printf '%s\\n' {auth_warn_q} >&2
    fi
  fi
  rm -f "$err_file"
  [ -n "$out" ]
}}

colabby_drive_pull() {{
  local subpath="$1"
  local dst="$2"
  colabby_rclone_setup
  mkdir -p "$dst"
  rclone copy {remote_base}/"$subpath" "$dst" \\
    --transfers 8 --checkers 16 --fast-list --drive-chunk-size 128M \\
    --multi-thread-streams 8 --multi-thread-cutoff 64M \\
    --stats 5s --stats-one-line --stats-log-level NOTICE
}}

colabby_drive_push() {{
  local src="$1"
  local subpath="$2"
  colabby_rclone_setup
  rclone copy "$src" {remote_base}/"$subpath" \\
    --transfers 2 --checkers 8 --fast-list --drive-chunk-size 32M --buffer-size 16M \\
    --stats 5s --stats-one-line --stats-log-level NOTICE
}}
""".strip()
