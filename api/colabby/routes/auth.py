"""First-time user registration, login, logout, and auth status routes."""

from __future__ import annotations

import re
from typing import Any, cast
import uuid

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from ..auth import (
    AuthRateLimiter,
    clear_session_cookie,
    dummy_password_work,
    get_session_user_from_request,
    has_valid_api_key,
    hash_password,
    issue_session_cookie,
    verify_password,
)
from ..context import AppContext

router = APIRouter(prefix="/api/auth", tags=["auth"])
_rate_limiter = AuthRateLimiter(max_attempts=15, window_sec=300.0)
_USERNAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._@+-]{1,119}$")


class AuthCredentialsRequest(BaseModel):
    """Username (or email) and password payload for initial registration or sign-in."""

    username: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=8, max_length=256)


class LoginRequest(BaseModel):
    """Username (or email) and password payload for login."""

    username: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=1, max_length=256)


def _ctx(request: Request) -> AppContext:
    return cast(AppContext, request.app.state.ctx)


@router.get("/status")
async def auth_status(request: Request) -> dict[str, Any]:
    """Return whether auth is enforced, registration is open, and current caller state."""
    ctx = _ctx(request)
    has_users = ctx.db.count_users() > 0
    user = get_session_user_from_request(request, ctx.db)
    api_key_ok = has_valid_api_key(request, ctx.settings)
    authenticated = (user is not None) or api_key_ok or (not ctx.settings.auth_enforced)
    return {
        "auth_enforced": ctx.settings.auth_enforced,
        "has_users": has_users,
        "registration_open": not has_users,
        "authenticated": authenticated,
        "user": user,
    }


@router.post("/register")
async def register_first_user(
    request: Request, response: Response, body: AuthCredentialsRequest
) -> dict[str, Any]:
    """Register the initial admin account (closed permanently once the first user exists)."""
    if not _rate_limiter.check_and_record(request):
        raise HTTPException(
            status_code=429, detail="Too many authentication attempts. Try again in a few minutes."
        )
    ctx = _ctx(request)
    username = body.username.strip()
    if not _USERNAME_RE.match(username):
        raise HTTPException(
            status_code=400,
            detail="Username or email must be 2-120 characters (letters, numbers, '.', '_', '@', '+', '-') starting with a letter or number.",
        )

    pw_hash = hash_password(body.password)
    try:
        user = ctx.db.create_first_user(
            user_id=uuid.uuid4().hex[:12],
            username=username,
            password_hash=pw_hash,
        )
    except ValueError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    issue_session_cookie(response, request, ctx.db, ctx.settings, user["id"])
    return {
        "authenticated": True,
        "user": {"id": user["id"], "username": user["username"]},
    }


@router.post("/login")
async def login(request: Request, response: Response, body: LoginRequest) -> dict[str, Any]:
    """Sign in with username & password and issue an HttpOnly session cookie."""
    if not _rate_limiter.check_and_record(request):
        raise HTTPException(
            status_code=429, detail="Too many login attempts. Try again in a few minutes."
        )
    ctx = _ctx(request)
    username = body.username.strip()
    user = ctx.db.get_user_by_username(username)
    if user is None:
        dummy_password_work(body.password)
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    if not verify_password(body.password, str(user["password_hash"])):
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    issue_session_cookie(response, request, ctx.db, ctx.settings, str(user["id"]))
    return {
        "authenticated": True,
        "user": {"id": str(user["id"]), "username": str(user["username"])},
    }


@router.post("/logout")
async def logout(request: Request, response: Response) -> dict[str, Any]:
    """Revoke the current browser session cookie."""
    ctx = _ctx(request)
    clear_session_cookie(response, request, ctx.db)
    return {"authenticated": False}
