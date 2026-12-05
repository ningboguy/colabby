"""Password hashing, session cookie management, and auth rate limiting."""

from __future__ import annotations

import base64
from collections import deque
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import secrets
import time
from typing import Any

from fastapi import Request, Response

from .config import Settings
from .db import Database, utc_now_iso

SESSION_COOKIE_NAME = "colabby_session"
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_DUMMY_SALT = b"colabby-dummy-salt"


def hash_password(password: str) -> str:
    """Hash a plaintext password using stdlib scrypt with a random 16-byte salt."""
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    dk_b64 = base64.b64encode(dk).decode("ascii")
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${dk_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored scrypt hash in constant time."""
    try:
        scheme, n_s, r_s, p_s, salt_b64, dk_b64 = stored_hash.split("$", 5)
        if scheme != "scrypt":
            return False
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected = base64.b64decode(dk_b64.encode("ascii"))
        candidate = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_s),
            r=int(r_s),
            p=int(p_s),
            dklen=len(expected),
        )
        return hmac.compare_digest(candidate, expected)
    except Exception:
        return False


def dummy_password_work(password: str) -> None:
    """Perform scrypt work for non-existent usernames to reduce timing side channels."""
    hashlib.scrypt(
        password.encode("utf-8"),
        salt=_DUMMY_SALT,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )


def hash_session_token(raw_token: str) -> str:
    """Compute SHA-256 hex digest of a session token for database storage."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def issue_session_cookie(
    response: Response,
    request: Request,
    db: Database,
    settings: Settings,
    user_id: str,
) -> None:
    """Create a DB-backed session token and set the HttpOnly browser cookie."""
    now = datetime.now(timezone.utc)
    ttl_days = max(1, int(settings.colabby_session_ttl_days))
    expires = now + timedelta(days=ttl_days)
    raw_token = secrets.token_urlsafe(32)
    db.prune_expired_auth_sessions(now_iso=now.isoformat())
    db.create_auth_session(
        token_hash=hash_session_token(raw_token),
        user_id=user_id,
        expires_at=expires.isoformat(),
    )
    is_https = (
        request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower() == "https"
        or settings.colabby_public_url.strip().lower().startswith("https://")
    )
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        max_age=ttl_days * 86400,
        httponly=True,
        samesite="lax",
        secure=is_https,
        path="/",
    )


def clear_session_cookie(response: Response, request: Request, db: Database) -> None:
    """Revoke the current cookie session (if any) and expire the browser cookie."""
    raw_token = request.cookies.get(SESSION_COOKIE_NAME, "").strip()
    if raw_token:
        db.delete_auth_session(hash_session_token(raw_token))
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")


def get_session_user_from_request(request: Request, db: Database) -> dict[str, Any] | None:
    """Return authenticated user dict from the session cookie, or None."""
    raw_token = request.cookies.get(SESSION_COOKIE_NAME, "").strip()
    if not raw_token:
        return None
    return db.get_auth_session_user(hash_session_token(raw_token), now_iso=utc_now_iso())


def has_valid_api_key(request: Request, settings: Settings) -> bool:
    """Return True if the request supplies a valid COLABBY_API_KEY via header or query."""
    expected = settings.colabby_api_key.strip()
    if not expected:
        return False
    auth_header = request.headers.get("authorization", "")
    bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
    api_key_hdr = request.headers.get("x-api-key", "").strip()
    query_key = request.query_params.get("api_key", "").strip()
    candidate = bearer or api_key_hdr or query_key
    return bool(candidate and hmac.compare_digest(candidate, expected))


class AuthRateLimiter:
    """Sliding-window per-client IP rate limiter for login and registration routes."""

    def __init__(self, *, max_attempts: int = 12, window_sec: float = 300.0) -> None:
        self.max_attempts = max_attempts
        self.window_sec = window_sec
        self._hits: dict[str, deque[float]] = {}

    @staticmethod
    def client_ip(request: Request) -> str:
        """Extract client IP honoring Cloudflare / reverse proxy headers."""
        cf_ip = request.headers.get("cf-connecting-ip", "").strip()
        if cf_ip:
            return cf_ip
        xff = request.headers.get("x-forwarded-for", "").strip()
        if xff:
            return xff.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def check_and_record(self, request: Request) -> bool:
        """Return True if allowed, False if rate limit is exceeded."""
        ip = self.client_ip(request)
        now = time.monotonic()
        cutoff = now - self.window_sec
        bucket = self._hits.setdefault(ip, deque())
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_attempts:
            return False
        bucket.append(now)
        return True
