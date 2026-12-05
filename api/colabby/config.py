"""Application settings loaded from environment variables and .env."""

from __future__ import annotations

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Runtime configuration for Colabby."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    colabby_host: str = "127.0.0.1"
    colabby_port: int = 8788
    colabby_public_url: str = ""
    colabby_data_dir: str = "./data"
    colabby_api_key: str = "sk-colabby-local"
    colabby_require_auth: bool = False
    colabby_session_ttl_days: int = 30
    colabby_max_upload_mb: int = 25
    colabby_cors_origins: str = "http://127.0.0.1:5173,http://localhost:5173"
    auto_start_on_request: bool = False

    hf_token: str = ""

    gpu_real_enabled: bool = False

    colab_bin: str = "~/.local/bin/colab"
    colab_ssh_key: str = "~/.ssh/id_ed25519_colab"

    rclone_bin: str = "rclone"
    rclone_remote: str = "gdrive"
    rclone_root: str = "Colabby"

    colabby_dsh_home: str = "~/.dsh"
    colabby_dsh_profile: str = "web"
    colabby_dsh_web_port: int = 3080
    colabby_dsh_public_url: str = ""

    default_idle_timeout_min: int = 30
    default_max_duration_min: int = 180
    default_cu_budget_cap: float = 25.0

    tunnel_local_port: int = 18100
    remote_llm_port: int = 8090
    remote_comfyui_port: int = 8188

    catalog_path: str = Field(
        default_factory=lambda: str(_project_root() / "catalog" / "models.yaml")
    )
    web_dist_dir: str = Field(default_factory=lambda: str(_project_root() / "web" / "dist"))

    @property
    def data_path(self) -> Path:
        """Resolved data directory path."""
        path = Path(self.colabby_data_dir).expanduser()
        if not path.is_absolute():
            path = _project_root() / path
        return path

    @property
    def db_path(self) -> Path:
        """Path to the SQLite database file."""
        return self.data_path / "colabby.db"

    @property
    def media_path(self) -> Path:
        """Directory storing uploaded reference inputs and generated media outputs."""
        return self.data_path / "media"

    @property
    def resolved_colab_bin(self) -> str:
        """Expanded colab CLI path."""
        return str(Path(self.colab_bin).expanduser())

    @property
    def resolved_ssh_key(self) -> Path:
        """Expanded SSH key path."""
        return Path(self.colab_ssh_key).expanduser()

    @property
    def resolved_dsh_home(self) -> Path:
        """Expanded DeepSeek Harness home directory."""
        return Path(self.colabby_dsh_home).expanduser()

    @property
    def local_gateway_base_url(self) -> str:
        """Local OpenAI-compatible base URL served by Colabby."""
        return f"http://{self.colabby_host}:{self.colabby_port}/v1"

    @property
    def local_anthropic_base_url(self) -> str:
        """Local Anthropic-compatible base URL served by Colabby."""
        return f"http://{self.colabby_host}:{self.colabby_port}"

    @property
    def public_base_url(self) -> str:
        """Public base URL when deployed behind HTTPS/tunnel, else local bind URL."""
        cleaned = self.colabby_public_url.strip().rstrip("/")
        if cleaned:
            return cleaned
        return f"http://{self.colabby_host}:{self.colabby_port}"

    @property
    def public_gateway_base_url(self) -> str:
        """Public OpenAI-compatible base URL for external clients."""
        return f"{self.public_base_url}/v1"

    @property
    def public_anthropic_base_url(self) -> str:
        """Public Anthropic-compatible base URL for external clients."""
        return self.public_base_url

    @property
    def cors_origins_list(self) -> list[str]:
        """Allowed CORS origins parsed from comma-separated config."""
        return [o.strip() for o in self.colabby_cors_origins.split(",") if o.strip()]

    @property
    def auth_enforced(self) -> bool:
        """Return True when auth is required (explicitly, non-loopback bind, or public URL)."""
        loopback = {"127.0.0.1", "localhost", "::1"}
        return bool(
            self.colabby_require_auth
            or bool(self.colabby_public_url.strip())
            or self.colabby_host.strip().lower() not in loopback
        )
