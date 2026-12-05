"""Tests for first-time user registration, cookie login/logout, public URLs, and upload limits."""

from __future__ import annotations

from pathlib import Path
import socket

from fastapi.testclient import TestClient

from colabby.colab.mock_provider import MockColabProvider
from colabby.config import Settings
from colabby.main import create_app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    catalog = Path(__file__).resolve().parent.parent / "catalog" / "models.yaml"
    base: dict[str, object] = {
        "colabby_data_dir": str(tmp_path / "data"),
        "gpu_real_enabled": False,
        "tunnel_local_port": _free_port(),
        "catalog_path": str(catalog),
        "colabby_dsh_home": str(tmp_path / "dsh"),
        "web_dist_dir": str(tmp_path / "no-dist"),
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def test_first_time_register_login_logout_and_cookie_auth(tmp_path: Path) -> None:
    cfg = _make_settings(
        tmp_path,
        colabby_api_key="sk-vps-secret",
        colabby_public_url="https://colabby.lukre.si",
    )
    assert cfg.auth_enforced is True
    assert cfg.public_gateway_base_url == "https://colabby.lukre.si/v1"

    app = create_app(cfg, provider_override=MockColabProvider(step_delay_sec=0.01))
    with TestClient(app, base_url="https://colabby.lukre.si") as client:
        # 1. Initially registration is open and protected endpoints reject unauthenticated calls
        st0 = client.get("/api/auth/status")
        assert st0.status_code == 200
        assert st0.json() == {
            "auth_enforced": True,
            "has_users": False,
            "registration_open": True,
            "authenticated": False,
            "user": None,
        }
        assert client.get("/api/system/status").status_code == 401

        # 2. First-time register accepts emails and sets HttpOnly cookie
        reg = client.post(
            "/api/auth/register",
            json={"username": "eric@yaofamily.in", "password": "strong-password-123"},
        )
        assert reg.status_code == 200
        assert reg.json()["authenticated"] is True
        assert reg.json()["user"]["username"] == "eric@yaofamily.in"
        assert "colabby_session" in client.cookies

        # 3. Second registration attempt is permanently blocked (403)
        reg2 = client.post(
            "/api/auth/register",
            json={"username": "intruder", "password": "another-password-123"},
        )
        assert reg2.status_code == 403

        # 4. Cookie authenticates API, snippets (public URL), and media endpoints seamlessly
        sys_res = client.get("/api/system/status")
        assert sys_res.status_code == 200
        assert sys_res.json()["gateway_url"] == "https://colabby.lukre.si/v1"
        assert sys_res.json()["anthropic_url"] == "https://colabby.lukre.si"

        snip_res = client.get("/api/harness/snippets")
        assert snip_res.status_code == 200
        assert "https://colabby.lukre.si/v1" in snip_res.json()["snippets"]["openai_env"]

        # 5. Logout revokes the cookie session
        out = client.post("/api/auth/logout")
        assert out.status_code == 200
        assert client.get("/api/system/status").status_code == 401

        # 6. Wrong password rejected, correct password logs back in
        bad = client.post(
            "/api/auth/login", json={"username": "eric@yaofamily.in", "password": "wrong"}
        )
        assert bad.status_code == 401

        good = client.post(
            "/api/auth/login",
            json={"username": "eric@yaofamily.in", "password": "strong-password-123"},
        )
        assert good.status_code == 200
        assert client.get("/api/system/status").status_code == 200


def test_fail_closed_when_api_key_empty_and_upload_limit(tmp_path: Path) -> None:
    cfg = _make_settings(
        tmp_path,
        colabby_api_key="",
        colabby_require_auth=True,
        colabby_max_upload_mb=1,
    )
    app = create_app(cfg, provider_override=MockColabProvider(step_delay_sec=0.01))
    with TestClient(app) as client:
        # Must fail closed even if API key is blank
        assert client.get("/api/system/status").status_code == 401

        # Register to get a valid cookie session, then verify >1 MiB upload is rejected with 413
        reg = client.post(
            "/api/auth/register",
            json={"username": "owner", "password": "strong-password-123"},
        )
        assert reg.status_code == 200

        oversized = b"\x89PNG\r\n\x1a\n" + (b"A" * (1024 * 1024 + 10))
        up = client.post(
            "/api/media/uploads",
            files={"file": ("big.png", oversized, "image/png")},
        )
        assert up.status_code == 413
