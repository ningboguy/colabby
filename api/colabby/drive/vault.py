"""Google Drive Vault backed by rclone (with 2 TB mock fallback for offline mode)."""

from __future__ import annotations

import asyncio
import base64
import configparser
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time
from typing import Any

from ..db import Database
from ..schemas import DriveArtifactRecord, DriveQuotaInfo

MOCK_TWO_TB_BYTES = 2 * 1024**4  # 2 TiB
_DEFAULT_CACHE_TTL_SEC = 60.0
_DRIVE_AUTH_EXIT_CODE = 41

_REMOTE_DRIVE_HELPER_PY = r'''
import concurrent.futures
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

AUTH_EXIT_CODE = 41
FOLDER_MIME = "application/vnd.google-apps.folder"
USER_AGENT = "Colabby-Drive/1.0"
DOWNLOAD_CHUNK_BYTES = 4 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 16 * 1024 * 1024


class DriveAuthError(Exception):
    pass


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _fmt_bytes(num: float) -> str:
    if num >= 1024**3:
        return f"{num / (1024**3):.3f} GiB"
    if num >= 1024**2:
        return f"{num / (1024**2):.1f} MiB"
    if num >= 1024:
        return f"{num / 1024:.1f} KiB"
    return f"{int(num)} B"


def _fmt_eta(seconds: float) -> str:
    secs = max(0, int(seconds))
    mins, rem = divmod(secs, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}h{mins:02d}m"
    if mins:
        return f"{mins}m{rem:02d}s"
    return f"{rem}s"


def _escape_q(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _parse_expiry_epoch(raw: str) -> float:
    text = (raw or "").strip()
    if not text:
        return 0.0
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return 0.0


class DriveClient:
    def __init__(self, cfg: dict) -> None:
        self.client_id = str(cfg.get("client_id") or "").strip()
        self.client_secret = str(cfg.get("client_secret") or "").strip()
        self.refresh_token = str(cfg.get("refresh_token") or "").strip()
        self.access_token = str(cfg.get("access_token") or "").strip()
        self.expiry_epoch = _parse_expiry_epoch(str(cfg.get("expiry") or ""))
        self.team_drive = str(cfg.get("team_drive") or "").strip()
        self.root_folder_id = str(cfg.get("root_folder_id") or "").strip()
        self.api_base = str(cfg.get("api_base") or "https://www.googleapis.com").rstrip("/")
        self.token_url = str(cfg.get("token_url") or "https://oauth2.googleapis.com/token")
        self._token_lock = threading.Lock()
        self._folder_lock = threading.Lock()
        self._folder_cache: dict[tuple[str, str], str] = {}

    @property
    def root_parent_id(self) -> str:
        return self.team_drive or self.root_folder_id or "root"

    def _refresh_token_locked(self) -> str:
        if not self.refresh_token or not self.client_id or not self.client_secret:
            if self.access_token:
                return self.access_token
            raise DriveAuthError("Missing OAuth refresh credentials in Drive config.")
        body = urllib.parse.urlencode(
            {
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "refresh_token": self.refresh_token,
                "grant_type": "refresh_token",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.token_url,
            data=body,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": USER_AGENT,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            if exc.code in (400, 401, 403) or "invalid_grant" in err_body.lower():
                raise DriveAuthError(f"OAuth token refresh rejected ({exc.code}): {err_body[:200]}") from exc
            raise
        token = str(data.get("access_token") or "").strip()
        if not token:
            raise DriveAuthError("OAuth token refresh returned no access_token.")
        expires_in = int(data.get("expires_in") or 3600)
        self.access_token = token
        self.expiry_epoch = time.time() + max(60, expires_in)
        return token

    def get_token(self, *, force_refresh: bool = False) -> str:
        with self._token_lock:
            now = time.time()
            if not force_refresh and self.access_token and (self.expiry_epoch == 0.0 or now < self.expiry_epoch - 120):
                return self.access_token
            return self._refresh_token_locked()

    def _list_params(self, extra: dict[str, str]) -> str:
        params = {
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        if self.team_drive:
            params["corpora"] = "drive"
            params["driveId"] = self.team_drive
        params.update(extra)
        return urllib.parse.urlencode(params)

    def _json_request(self, method: str, url: str, payload: dict | None = None) -> dict:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        force_refresh = False
        for attempt in range(5):
            token = self.get_token(force_refresh=force_refresh)
            force_refresh = False
            headers = {
                "Authorization": f"Bearer {token}",
                "User-Agent": USER_AGENT,
            }
            if body is not None:
                headers["Content-Type"] = "application/json; charset=UTF-8"
            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw.strip() else {}
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                if exc.code == 401 and attempt == 0:
                    force_refresh = True
                    continue
                if exc.code in (401, 403) and "invalid_grant" in err_body.lower():
                    raise DriveAuthError(err_body[:200]) from exc
                if exc.code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(min(10.0, 1.5 * (2**attempt)))
                    continue
                if exc.code == 401:
                    raise DriveAuthError(f"Drive API unauthorized (401): {err_body[:200]}") from exc
                raise RuntimeError(f"Drive API {method} failed ({exc.code}): {err_body[:240]}") from exc
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt < 4:
                    time.sleep(min(10.0, 1.5 * (2**attempt)))
                    continue
                raise
        raise RuntimeError(f"Drive API {method} failed after retries")

    def find_child(self, parent_id: str, name: str, *, folder_only: bool = False) -> dict | None:
        q = f"'{parent_id}' in parents and name = '{_escape_q(name)}' and trashed = false"
        if folder_only:
            q += f" and mimeType = '{FOLDER_MIME}'"
        qs = self._list_params({"q": q, "fields": "files(id,name,mimeType,size)", "pageSize": "1"})
        data = self._json_request("GET", f"{self.api_base}/drive/v3/files?{qs}")
        files = data.get("files") or []
        return files[0] if files else None

    def resolve_folder(self, path: str, *, create: bool = False) -> str | None:
        parts = [p for p in path.strip("/").split("/") if p]
        parent = self.root_parent_id
        for part in parts:
            cache_key = (parent, part)
            with self._folder_lock:
                cached = self._folder_cache.get(cache_key)
                if cached:
                    parent = cached
                    continue
                found = self.find_child(parent, part, folder_only=True)
                if found:
                    folder_id = str(found["id"])
                    self._folder_cache[cache_key] = folder_id
                    parent = folder_id
                    continue
                if not create:
                    return None
                qs = urllib.parse.urlencode({"supportsAllDrives": "true", "fields": "id"})
                created = self._json_request(
                    "POST",
                    f"{self.api_base}/drive/v3/files?{qs}",
                    {"name": part, "mimeType": FOLDER_MIME, "parents": [parent]},
                )
                folder_id = str(created["id"])
                self._folder_cache[cache_key] = folder_id
                parent = folder_id
        return parent

    def list_children(self, folder_id: str) -> list[dict]:
        items: list[dict] = []
        page_token = ""
        while True:
            extra = {
                "q": f"'{folder_id}' in parents and trashed = false",
                "fields": "nextPageToken,files(id,name,mimeType,size)",
                "pageSize": "1000",
            }
            if page_token:
                extra["pageToken"] = page_token
            qs = self._list_params(extra)
            data = self._json_request("GET", f"{self.api_base}/drive/v3/files?{qs}")
            items.extend(data.get("files") or [])
            page_token = str(data.get("nextPageToken") or "")
            if not page_token:
                break
        return items

    def list_files_recursive(self, folder_id: str, prefix: str = "") -> list[tuple[str, str, int]]:
        results: list[tuple[str, str, int]] = []
        for item in self.list_children(folder_id):
            name = str(item.get("name") or "")
            if not name:
                continue
            rel = f"{prefix}/{name}" if prefix else name
            mime = str(item.get("mimeType") or "")
            if mime == FOLDER_MIME:
                results.extend(self.list_files_recursive(str(item["id"]), rel))
            elif not mime.startswith("application/vnd.google-apps."):
                results.append((str(item["id"]), rel, int(item.get("size") or 0)))
        return results

    def download_file(self, file_id: str, dest: Path, expected_size: int, on_bytes) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and expected_size >= 0 and dest.stat().st_size == expected_size:
            on_bytes(expected_size)
            return
        part_path = dest.with_name(dest.name + ".colabby.part")
        url = f"{self.api_base}/drive/v3/files/{urllib.parse.quote(file_id)}?alt=media&supportsAllDrives=true"
        written = 0
        force_refresh = False
        for attempt in range(5):
            token = self.get_token(force_refresh=force_refresh)
            force_refresh = False
            headers = {
                "Authorization": f"Bearer {token}",
                "User-Agent": USER_AGENT,
            }
            mode = "wb"
            if written > 0:
                headers["Range"] = f"bytes={written}-"
                mode = "ab"
            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    if written > 0 and resp.status != 206:
                        on_bytes(-written)
                        written = 0
                        mode = "wb"
                    with open(part_path, mode) as fh:
                        while True:
                            chunk = resp.read(DOWNLOAD_CHUNK_BYTES)
                            if not chunk:
                                break
                            fh.write(chunk)
                            written += len(chunk)
                            on_bytes(len(chunk))
                os.replace(part_path, dest)
                return
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and attempt == 0:
                    force_refresh = True
                    continue
                if exc.code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(min(12.0, 1.5 * (2**attempt)))
                    continue
                raise RuntimeError(f"Drive download failed ({exc.code}) for {dest.name}") from exc
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt < 4:
                    time.sleep(min(12.0, 1.5 * (2**attempt)))
                    continue
                raise

    def _initiate_resumable_upload(self, parent_id: str, name: str, existing_id: str | None) -> str:
        if existing_id:
            url = (
                f"{self.api_base}/upload/drive/v3/files/{urllib.parse.quote(existing_id)}"
                "?uploadType=resumable&supportsAllDrives=true"
            )
            method = "PATCH"
            meta = {"name": name}
        else:
            url = f"{self.api_base}/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=true"
            method = "POST"
            meta = {"name": name, "parents": [parent_id]}
        body = json.dumps(meta).encode("utf-8")
        force_refresh = False
        for attempt in range(5):
            token = self.get_token(force_refresh=force_refresh)
            force_refresh = False
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json; charset=UTF-8",
                    "User-Agent": USER_AGENT,
                },
                method=method,
            )
            try:
                with _NO_REDIRECT_OPENER.open(req, timeout=60) as resp:
                    loc = resp.headers.get("Location")
                    if loc:
                        return loc
                    raise RuntimeError("Drive resumable upload init returned no Location header")
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                if exc.code == 401 and attempt == 0:
                    force_refresh = True
                    continue
                if exc.code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(min(10.0, 1.5 * (2**attempt)))
                    continue
                raise RuntimeError(f"Drive upload init failed ({exc.code}): {err_body[:240]}") from exc
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt < 4:
                    time.sleep(min(10.0, 1.5 * (2**attempt)))
                    continue
                raise
        raise RuntimeError(f"Drive upload init failed for {name}")

    def _query_upload_offset(self, session_url: str, total_size: int) -> int:
        token = self.get_token()
        req = urllib.request.Request(
            session_url,
            data=b"",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Length": "0",
                "Content-Range": f"bytes */{total_size}",
                "User-Agent": USER_AGENT,
            },
            method="PUT",
        )
        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=30) as resp:
                if resp.status in (200, 201):
                    return total_size
        except urllib.error.HTTPError as exc:
            if exc.code == 308:
                rng = exc.headers.get("Range") or ""
                if rng.startswith("bytes=0-"):
                    return int(rng.split("-", 1)[1]) + 1
                return 0
            raise
        return 0

    def upload_file(self, src: Path, parent_id: str, existing_id: str | None, on_bytes) -> None:
        total_size = src.stat().st_size
        session_url = self._initiate_resumable_upload(parent_id, src.name, existing_id)
        if total_size == 0:
            token = self.get_token()
            req = urllib.request.Request(
                session_url,
                data=b"",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Length": "0",
                    "User-Agent": USER_AGENT,
                },
                method="PUT",
            )
            with _NO_REDIRECT_OPENER.open(req, timeout=60):
                return

        offset = 0
        with open(src, "rb") as fh:
            while offset < total_size:
                fh.seek(offset)
                chunk = fh.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                end = offset + len(chunk) - 1
                chunk_done = False
                for attempt in range(5):
                    token = self.get_token(force_refresh=(attempt > 0))
                    req = urllib.request.Request(
                        session_url,
                        data=chunk,
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Content-Length": str(len(chunk)),
                            "Content-Range": f"bytes {offset}-{end}/{total_size}",
                            "User-Agent": USER_AGENT,
                        },
                        method="PUT",
                    )
                    try:
                        with _NO_REDIRECT_OPENER.open(req, timeout=180) as resp:
                            if resp.status in (200, 201):
                                on_bytes(len(chunk))
                                offset = total_size
                                chunk_done = True
                                break
                    except urllib.error.HTTPError as exc:
                        if exc.code == 308:
                            rng = exc.headers.get("Range") or ""
                            new_off = int(rng.split("-", 1)[1]) + 1 if rng.startswith("bytes=0-") else end + 1
                            delta = max(0, new_off - offset)
                            on_bytes(delta)
                            offset = new_off
                            chunk_done = True
                            break
                        if exc.code in (401, 429, 500, 502, 503, 504) and attempt < 4:
                            time.sleep(min(12.0, 1.5 * (2**attempt)))
                            try:
                                confirmed = self._query_upload_offset(session_url, total_size)
                                if confirmed > offset:
                                    on_bytes(confirmed - offset)
                                    offset = confirmed
                                    chunk_done = True
                                    break
                            except Exception:
                                pass
                            continue
                        err_body = exc.read().decode("utf-8", errors="replace")
                        raise RuntimeError(f"Drive upload failed ({exc.code}) for {src.name}: {err_body[:200]}") from exc
                    except (urllib.error.URLError, TimeoutError, OSError):
                        if attempt < 4:
                            time.sleep(min(12.0, 1.5 * (2**attempt)))
                            try:
                                confirmed = self._query_upload_offset(session_url, total_size)
                                if confirmed > offset:
                                    on_bytes(confirmed - offset)
                                    offset = confirmed
                                    chunk_done = True
                                    break
                            except Exception:
                                pass
                            continue
                        raise
                if not chunk_done:
                    raise RuntimeError(f"Drive upload stalled for {src.name} at offset {offset}")


class _ProgressReporter:
    def __init__(self, total_bytes: int, total_files: int) -> None:
        self.total_bytes = max(0, total_bytes)
        self.total_files = total_files
        self.done_bytes = 0
        self.done_files = 0
        self.start_ts = time.monotonic()
        self.prev_bytes = 0
        self.prev_ts = self.start_ts
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def add_bytes(self, delta: int) -> None:
        with self._lock:
            self.done_bytes = max(0, self.done_bytes + delta)

    def file_done(self) -> None:
        with self._lock:
            self.done_files += 1

    def _emit(self, *, final: bool = False) -> None:
        with self._lock:
            cur = self.done_bytes
            files = self.done_files
        now = time.monotonic()
        dt = max(0.1, now - self.prev_ts)
        elapsed = max(0.1, now - self.start_ts)
        speed = (cur / elapsed) if final else max(0.0, (cur - self.prev_bytes) / dt)
        if not final and speed <= 0:
            speed = cur / elapsed
        self.prev_bytes = cur
        self.prev_ts = now
        if self.total_bytes > 0:
            pct = 100.0 if final else min(100.0, (cur / self.total_bytes) * 100.0)
            eta = "0s" if (final or cur >= self.total_bytes or speed <= 0) else _fmt_eta((self.total_bytes - cur) / speed)
            print(
                f"NOTICE: Transferred: {_fmt_bytes(cur)} / {_fmt_bytes(self.total_bytes)}, "
                f"{pct:.0f}%, {_fmt_bytes(speed)}/s, ETA {eta} (xfr#{files}/{self.total_files})",
                flush=True,
            )
        else:
            print(f"NOTICE: Transferred: {_fmt_bytes(cur)} / 0 B, -, {_fmt_bytes(speed)}/s", flush=True)

    def _loop(self) -> None:
        while not self._stop.wait(5.0):
            self._emit(final=False)

    def finish(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._emit(final=True)


def main() -> int:
    if len(sys.argv) < 4:
        sys.stderr.write("Usage: colabby_drive.py <exists|pull|push> <config_json> <root_folder> ...\n")
        return 2
    cmd, cfg_path, root_folder = sys.argv[1], sys.argv[2], sys.argv[3]
    if not os.path.isfile(cfg_path):
        return 1
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if not cfg:
        return 1

    client = DriveClient(cfg)
    try:
        if cmd == "exists":
            subpath = sys.argv[4]
            folder_id = client.resolve_folder(f"{root_folder.strip('/')}/{subpath.strip('/')}", create=False)
            if not folder_id:
                return 1
            return 0 if client.list_children(folder_id) else 1

        if cmd == "pull":
            subpath, dst = sys.argv[4], Path(sys.argv[5])
            dst.mkdir(parents=True, exist_ok=True)
            folder_id = client.resolve_folder(f"{root_folder.strip('/')}/{subpath.strip('/')}", create=False)
            if not folder_id:
                sys.stderr.write(f"Drive path not found: {root_folder}/{subpath}\n")
                return 1
            files = client.list_files_recursive(folder_id)
            if not files:
                return 0
            total_bytes = sum(sz for _, _, sz in files)
            progress = _ProgressReporter(total_bytes, len(files))
            progress.start()
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                    futures = []
                    for file_id, rel, sz in files:
                        def _job(fid=file_id, target=dst / rel, size=sz):
                            client.download_file(fid, target, size, progress.add_bytes)
                            progress.file_done()
                        futures.append(pool.submit(_job))
                    for fut in concurrent.futures.as_completed(futures):
                        fut.result()
            finally:
                progress.finish()
            return 0

        if cmd == "push":
            src, subpath = Path(sys.argv[4]), sys.argv[5]
            if not src.exists():
                sys.stderr.write(f"Local source not found: {src}\n")
                return 1
            local_files: list[tuple[Path, str, int]] = []
            if src.is_file():
                local_files.append((src, src.name, src.stat().st_size))
            else:
                for root, _, names in os.walk(src):
                    for name in sorted(names):
                        fpath = Path(root) / name
                        if not fpath.is_file() or fpath.is_symlink():
                            continue
                        rel = fpath.relative_to(src).as_posix()
                        local_files.append((fpath, rel, fpath.stat().st_size))
            if not local_files:
                return 0
            base_remote = f"{root_folder.strip('/')}/{subpath.strip('/')}"
            base_folder_id = client.resolve_folder(base_remote, create=True)
            assert base_folder_id is not None

            folder_id_by_rel: dict[str, str] = {"": base_folder_id}
            existing_by_folder: dict[str, dict[str, tuple[str, int]]] = {}
            for _, rel, _ in local_files:
                rel_dir = str(Path(rel).parent.as_posix())
                if rel_dir == ".":
                    rel_dir = ""
                if rel_dir not in folder_id_by_rel:
                    fid = client.resolve_folder(f"{base_remote}/{rel_dir}", create=True)
                    assert fid is not None
                    folder_id_by_rel[rel_dir] = fid
                fid = folder_id_by_rel[rel_dir]
                if fid not in existing_by_folder:
                    existing_by_folder[fid] = {
                        str(item["name"]): (str(item["id"]), int(item.get("size") or -1))
                        for item in client.list_children(fid)
                        if item.get("mimeType") != FOLDER_MIME and item.get("name")
                    }

            total_bytes = sum(sz for _, _, sz in local_files)
            progress = _ProgressReporter(total_bytes, len(local_files))
            progress.start()
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    futures = []
                    for fpath, rel, sz in local_files:
                        rel_dir = str(Path(rel).parent.as_posix())
                        if rel_dir == ".":
                            rel_dir = ""
                        parent_id = folder_id_by_rel[rel_dir]
                        existing = existing_by_folder[parent_id].get(fpath.name)
                        if existing is not None and existing[1] == sz:
                            progress.add_bytes(sz)
                            progress.file_done()
                            continue
                        existing_id = existing[0] if existing is not None else None
                        def _job(p=fpath, pid=parent_id, eid=existing_id):
                            client.upload_file(p, pid, eid, progress.add_bytes)
                            progress.file_done()
                        futures.append(pool.submit(_job))
                    for fut in concurrent.futures.as_completed(futures):
                        fut.result()
            finally:
                progress.finish()
            return 0

        sys.stderr.write(f"Unknown Drive command: {cmd}\n")
        return 2
    except DriveAuthError as exc:
        sys.stderr.write(f"[drive] Auth error: {exc}\n")
        return AUTH_EXIT_CODE


if __name__ == "__main__":
    sys.exit(main())
'''.strip()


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

    def extract_remote_oauth_config(self, conf_path: Path | None = None) -> dict[str, Any] | None:
        """Extract OAuth credentials for `self.remote` from rclone.conf for direct Drive v3 API."""
        path = conf_path or self.find_rclone_conf()
        if path is None:
            return None
        parser = configparser.ConfigParser(interpolation=None)
        try:
            parser.read(path, encoding="utf-8")
        except (OSError, configparser.Error):
            return None
        if not parser.has_section(self.remote):
            return None
        sec = parser[self.remote]
        token_raw = sec.get("token", "").strip()
        token_data: dict[str, Any] = {}
        if token_raw:
            try:
                parsed = json.loads(token_raw)
                if isinstance(parsed, dict):
                    token_data = parsed
            except json.JSONDecodeError:
                token_data = {}
        payload: dict[str, Any] = {
            "client_id": sec.get("client_id", "").strip(),
            "client_secret": sec.get("client_secret", "").strip(),
            "refresh_token": str(token_data.get("refresh_token") or "").strip(),
            "access_token": str(token_data.get("access_token") or "").strip(),
            "expiry": str(token_data.get("expiry") or "").strip(),
            "team_drive": sec.get("team_drive", "").strip(),
            "root_folder_id": sec.get("root_folder_id", "").strip(),
        }
        if not payload["refresh_token"] and not payload["access_token"]:
            return None
        return payload

    def build_remote_sync_helpers(self) -> str:
        """Generate pure-Python Google Drive v3 bash helpers for Colab runtimes.

        Avoids installing/running the `rclone` binary inside Colab GPU runtimes, which triggers
        Google Colab's anti-abuse session revocation (googlecolab/google-colab-cli#364).
        Note: Never log the base64-encoded OAuth payload.
        """
        oauth_b64 = ""
        if self.gpu_real_enabled:
            oauth_cfg = self.extract_remote_oauth_config()
            if oauth_cfg is not None:
                oauth_b64 = base64.b64encode(
                    json.dumps(oauth_cfg, separators=(",", ":")).encode("utf-8")
                ).decode("ascii")

        root_folder_q = shlex.quote(self.root_folder)
        oauth_b64_q = shlex.quote(oauth_b64)
        auth_warn_q = shlex.quote(
            f"[drive] Warning: Google Drive token expired or invalid; "
            f"run 'rclone config reconnect {self.remote}:' on host. Skipping Drive cache."
        )
        return f"""
colabby_drive_setup() {{
  if [ ! -f /tmp/colabby_drive.py ]; then
    cat <<'__COLABBY_DRIVE_PY__' > /tmp/colabby_drive.py
{_REMOTE_DRIVE_HELPER_PY}
__COLABBY_DRIVE_PY__
  fi
  mkdir -p /root/.config/colabby
  if [ -n {oauth_b64_q} ] && [ ! -f /root/.config/colabby/drive_oauth.json ]; then
    printf '%s' {oauth_b64_q} | base64 -d > /root/.config/colabby/drive_oauth.json
    chmod 600 /root/.config/colabby/drive_oauth.json
  fi
}}

colabby_drive_exists() {{
  local subpath="$1"
  colabby_drive_setup
  if [ ! -f /root/.config/colabby/drive_oauth.json ]; then
    return 1
  fi
  local rc=0
  python3 -u /tmp/colabby_drive.py exists /root/.config/colabby/drive_oauth.json {root_folder_q} "$subpath" || rc=$?
  if [ "$rc" -eq {_DRIVE_AUTH_EXIT_CODE} ]; then
    if [ -z "${{COLABBY_DRIVE_AUTH_WARNED:-}}" ]; then
      COLABBY_DRIVE_AUTH_WARNED=1
      printf '%s\\n' {auth_warn_q} >&2
    fi
    return 1
  fi
  [ "$rc" -eq 0 ]
}}

colabby_drive_pull() {{
  local subpath="$1"
  local dst="$2"
  colabby_drive_setup
  mkdir -p "$dst"
  python3 -u /tmp/colabby_drive.py pull /root/.config/colabby/drive_oauth.json {root_folder_q} "$subpath" "$dst"
}}

colabby_drive_push() {{
  local src="$1"
  local subpath="$2"
  colabby_drive_setup
  python3 -u /tmp/colabby_drive.py push /root/.config/colabby/drive_oauth.json {root_folder_q} "$src" "$subpath"
}}
""".strip()
