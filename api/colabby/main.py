"""FastAPI application factory and lifespan manager for Colabby."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .auth import get_session_user_from_request, has_valid_api_key
from .colab.cli_provider import ColabCliProvider
from .colab.mock_provider import MockColabProvider
from .colab.provider import ColabProvider
from .colab.tunnel import TunnelManager
from .config import Settings
from .context import AppContext
from .db import Database
from .drive.vault import DriveVault
from .gateway.proxy import create_gateway_router
from .harness.dsh import DshBridge
from .media.service import MediaService
from .orchestrator import SessionOrchestrator
from .routes import auth, drive, harness, media, models, sessions, system
from .watchdog import Watchdog


def create_app(
    settings: Settings | None = None,
    *,
    provider_override: ColabProvider | None = None,
    watchdog_poll_sec: float = 15.0,
) -> FastAPI:
    """Create and wire the Colabby FastAPI application."""
    cfg = settings or Settings()
    db = Database(cfg.db_path)
    db.seed_catalog(Path(cfg.catalog_path))

    if provider_override is not None:
        provider = provider_override
    elif cfg.gpu_real_enabled:
        provider = ColabCliProvider(cfg.resolved_colab_bin, cfg.resolved_ssh_key)
    else:
        provider = MockColabProvider()

    tunnel = TunnelManager(
        colab_bin=cfg.resolved_colab_bin,
        ssh_key_path=cfg.resolved_ssh_key,
        local_port=cfg.tunnel_local_port,
        remote_port=cfg.remote_llm_port,
        is_mock=provider.is_mock,
    )
    vault = DriveVault(
        db=db,
        rclone_bin=cfg.rclone_bin,
        remote=cfg.rclone_remote,
        root_folder=cfg.rclone_root,
        gpu_real_enabled=cfg.gpu_real_enabled,
    )
    orchestrator = SessionOrchestrator(
        settings=cfg,
        db=db,
        provider=provider,
        tunnel=tunnel,
        vault=vault,
    )
    watchdog = Watchdog(db=db, orchestrator=orchestrator, poll_interval_sec=watchdog_poll_sec)
    dsh = DshBridge(cfg)
    media_svc = MediaService(settings=cfg, db=db, orchestrator=orchestrator)
    ctx = AppContext(
        settings=cfg,
        db=db,
        provider=provider,
        tunnel=tunnel,
        vault=vault,
        orchestrator=orchestrator,
        watchdog=watchdog,
        dsh=dsh,
        media=media_svc,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await orchestrator.reconcile_sessions(on_startup=True)
        watchdog.start()
        try:
            yield
        finally:
            await media_svc.stop()
            await watchdog.stop()
            await tunnel.stop()
            dsh.stop_web()

    application = FastAPI(title="Colabby", version="0.1.0", lifespan=lifespan)
    application.state.ctx = ctx

    _PUBLIC_API_PATHS = {
        "/api/health",
        "/api/auth/status",
        "/api/auth/register",
        "/api/auth/login",
        "/api/auth/logout",
    }

    @application.middleware("http")
    async def api_key_guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        path = request.url.path
        if (
            cfg.auth_enforced
            and request.method != "OPTIONS"
            and (path.startswith("/v1/") or path == "/v1" or path.startswith("/api/"))
            and path not in _PUBLIC_API_PATHS
        ):
            authed = has_valid_api_key(request, cfg) or (
                get_session_user_from_request(request, db) is not None
            )
            if not authed:
                return JSONResponse(
                    status_code=401,
                    content={
                        "error": {
                            "message": "Authentication required. Sign in or provide a valid Colabby API key.",
                            "type": "authentication_error",
                        }
                    },
                )
        return await call_next(request)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(auth.router)
    application.include_router(system.router)
    application.include_router(models.router)
    application.include_router(drive.router)
    application.include_router(sessions.router)
    application.include_router(harness.router)
    application.include_router(media.router)
    application.include_router(create_gateway_router(orchestrator, media_service=media_svc))

    dist_dir = Path(cfg.web_dist_dir)
    if dist_dir.is_dir():
        resolved_dist = dist_dir.resolve()
        assets_dir = resolved_dist / "assets"
        if assets_dir.is_dir():
            application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @application.get("/{full_path:path}", include_in_schema=False)
        async def spa_fallback(full_path: str) -> FileResponse:
            if full_path.startswith(("api/", "v1/")):
                raise HTTPException(status_code=404, detail="Not found")
            if full_path:
                candidate = (resolved_dist / full_path).resolve()
                if candidate.is_relative_to(resolved_dist) and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(resolved_dist / "index.html")

    return application


app = create_app()
