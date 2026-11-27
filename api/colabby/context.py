"""Application state container attached to FastAPI `app.state`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .colab.provider import ColabProvider
from .colab.tunnel import TunnelManager
from .config import Settings
from .db import Database
from .drive.vault import DriveVault
from .harness.dsh import DshBridge
from .orchestrator import SessionOrchestrator
from .watchdog import Watchdog

if TYPE_CHECKING:
    from .media.service import MediaService


@dataclass(slots=True)
class AppContext:
    """Shared service container for API routes."""

    settings: Settings
    db: Database
    provider: ColabProvider
    tunnel: TunnelManager
    vault: DriveVault
    orchestrator: SessionOrchestrator
    watchdog: Watchdog
    dsh: DshBridge
    media: MediaService
