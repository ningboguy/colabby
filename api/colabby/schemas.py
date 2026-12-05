"""Pydantic schemas and StrEnum definitions for Colabby."""

from __future__ import annotations

from enum import StrEnum
from typing import Any
from pydantic import BaseModel, Field


class EngineType(StrEnum):
    """Supported inference/runtime engines."""

    MAYA = "maya"
    LLAMACPP = "llamacpp"
    VLLM = "vllm"
    COMFYUI = "comfyui"


class GpuTier(StrEnum):
    """Google Colab compute tiers."""

    CPU = "CPU"
    T4 = "T4"
    L4 = "L4"
    A100 = "A100"
    G4 = "G4"


class StoragePolicy(StrEnum):
    """Where model weights live across sessions."""

    DRIVE_CACHED = "drive_cached"
    EPHEMERAL_HF = "ephemeral_hf"


class SessionKind(StrEnum):
    """Purpose of a Colab session."""

    LLM = "llm"
    PREP = "prep"
    MEDIA = "media"


class SessionStatus(StrEnum):
    """Lifecycle states for a managed Colab session."""

    QUEUED = "queued"
    ALLOCATING = "allocating"
    WAITING_CAPACITY = "waiting_capacity"
    PREPARING = "preparing"
    LOADING = "loading"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


class LifecycleMode(StrEnum):
    """Auto-shutdown policy for an active LLM session."""

    IDLE_AUTO_STOP = "idle_auto_stop"
    KEEP_RUNNING = "keep_running"
    RUN_ONCE = "run_once"


class ModelRecord(BaseModel):
    """Catalog entry for a runnable model."""

    slug: str
    name: str
    hf_repo: str
    engine: EngineType
    recommended_gpu: GpuTier
    size_gb: float = 0.0
    min_vram_gb: int = 16
    default_ctx: int = 32768
    max_ctx: int = 131072
    storage_policy: StoragePolicy = StoragePolicy.DRIVE_CACHED
    description: str = ""
    is_builtin: bool = False
    engine_config: dict[str, Any] = Field(default_factory=dict)
    drive_cached: bool = False
    drive_size_bytes: int = 0
    drive_status: str = "not_cached"
    created_at: str = ""


class CreateModelRequest(BaseModel):
    """Request body for adding a custom Hugging Face model to the catalog."""

    slug: str = Field(min_length=2, max_length=80, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    name: str = Field(min_length=2, max_length=120)
    hf_repo: str = Field(min_length=3, max_length=200)
    engine: EngineType = EngineType.LLAMACPP
    recommended_gpu: GpuTier = GpuTier.L4
    size_gb: float = Field(default=20.0, ge=0.1, le=500.0)
    min_vram_gb: int = Field(default=24, ge=4, le=192)
    default_ctx: int = Field(default=32768, ge=1024, le=1048576)
    max_ctx: int = Field(default=131072, ge=1024, le=1048576)
    storage_policy: StoragePolicy = StoragePolicy.DRIVE_CACHED
    description: str = ""
    engine_config: dict[str, Any] = Field(default_factory=dict)


class StartSessionRequest(BaseModel):
    """Request body for starting an LLM runtime session."""

    model_slug: str
    gpu_tier: GpuTier | None = None
    fallback_gpu_tiers: list[GpuTier] = Field(default_factory=list)
    context_length: int | None = Field(default=None, ge=1024, le=1048576)
    storage_policy: StoragePolicy | None = None
    lifecycle_mode: LifecycleMode = LifecycleMode.IDLE_AUTO_STOP
    idle_timeout_min: int | None = Field(default=None, ge=1, le=1440)
    max_duration_min: int | None = Field(default=None, ge=5, le=1440)
    cu_budget_cap: float | None = Field(default=None, ge=0.1, le=500.0)
    save_to_drive: bool = True


class RuntimeSettingsPatch(BaseModel):
    """Request body for updating runtime gateway preferences."""

    auto_start_on_request: bool | None = None


class UpdateLifecycleRequest(BaseModel):
    """Request body for updating keep-running / auto-stop settings on a live session."""

    lifecycle_mode: LifecycleMode | None = None
    idle_timeout_min: int | None = Field(default=None, ge=1, le=1440)
    max_duration_min: int | None = Field(default=None, ge=5, le=1440)
    cu_budget_cap: float | None = Field(default=None, ge=0.1, le=500.0)


class SessionRecord(BaseModel):
    """Persisted session metadata and live runtime telemetry."""

    id: str
    colab_session_name: str
    kind: SessionKind
    model_slug: str
    engine: EngineType
    gpu_tier: GpuTier
    actual_gpu: str = ""
    context_length: int = 32768
    storage_policy: StoragePolicy = StoragePolicy.DRIVE_CACHED
    lifecycle_mode: LifecycleMode = LifecycleMode.IDLE_AUTO_STOP
    idle_timeout_min: int = 30
    max_duration_min: int = 180
    cu_budget_cap: float = 25.0
    status: SessionStatus = SessionStatus.QUEUED
    status_detail: str = ""
    local_port: int = 18100
    remote_port: int = 8090
    tunnel_healthy: bool = False
    cu_rate_hourly: float = 0.0
    cu_spent_est: float = 0.0
    request_count: int = 0
    error_message: str = ""
    created_at: str
    started_at: str | None = None
    ready_at: str | None = None
    last_activity_at: str | None = None
    stopped_at: str | None = None


class SessionLogRecord(BaseModel):
    """Single log line emitted during session lifecycle."""

    id: int
    session_id: str
    phase: str
    level: str
    message: str
    created_at: str


class DriveArtifactRecord(BaseModel):
    """Cached artifact metadata inside Google Drive Vault."""

    slug: str
    kind: str
    remote_path: str
    size_bytes: int
    status: str
    checksum: str = ""
    updated_at: str


class DriveQuotaInfo(BaseModel):
    """Google Drive storage quota summary."""

    total_bytes: int
    used_bytes: int
    free_bytes: int
    remote: str
    root_path: str
    configured: bool
    is_mock: bool


class DshSyncRequest(BaseModel):
    """Request body for syncing Colabby models into DeepSeek Harness."""

    profile: str | None = None
    model_slugs: list[str] | None = None


class DoctorCheck(BaseModel):
    """Single dependency/tool check item."""

    name: str
    ok: bool
    version: str = ""
    detail: str = ""
    install_hint: str = ""


class MediaKind(StrEnum):
    """Generated media output type."""

    IMAGE = "image"
    VIDEO = "video"


class MediaJobStatus(StrEnum):
    """Lifecycle states for a queued/running ComfyUI generation job."""

    QUEUED = "queued"
    BOOTING_GPU = "booting_gpu"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class MediaWorkflowPreset(BaseModel):
    """Built-in or custom ComfyUI workflow preset."""

    id: str
    name: str
    kind: MediaKind
    mode: str
    model_slug: str
    recommended_gpu: GpuTier
    description: str
    requires_image: bool = False
    defaults: dict[str, Any] = Field(default_factory=dict)


class CreateMediaJobRequest(BaseModel):
    """Request body for enqueuing an image or video generation job."""

    workflow_id: str = "flux-schnell-t2i"
    model_slug: str | None = None
    prompt: str = ""
    negative_prompt: str = ""
    gpu_tier: GpuTier | None = None
    fallback_gpu_tiers: list[GpuTier] = Field(default_factory=list)
    storage_policy: StoragePolicy | None = None
    run_once: bool = True
    preview_mode: bool = False
    idle_timeout_min: int = Field(default=15, ge=1, le=1440)
    stop_active_llm: bool = False
    width: int = Field(default=1024, ge=256, le=2048)
    height: int = Field(default=1024, ge=256, le=2048)
    steps: int = Field(default=4, ge=1, le=100)
    cfg: float = Field(default=1.0, ge=0.0, le=30.0)
    denoise: float = Field(default=0.65, ge=0.05, le=1.0)
    seed: int | None = None
    frames: int = Field(default=49, ge=9, le=241)
    fps: int = Field(default=24, ge=8, le=60)
    input_image: str | None = None
    custom_workflow_json: dict[str, Any] | None = None
    lora_repo: str | None = None
    lora_filename: str | None = None
    lora_strength: float = Field(default=0.85, ge=0.0, le=2.0)


class MediaJobRecord(BaseModel):
    """Persisted ComfyUI image/video generation job record."""

    id: str
    session_id: str | None = None
    workflow_id: str
    kind: MediaKind
    model_slug: str
    gpu_tier: GpuTier
    run_once: bool = True
    prompt: str = ""
    negative_prompt: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    input_files: list[str] = Field(default_factory=list)
    output_files: list[str] = Field(default_factory=list)
    status: MediaJobStatus = MediaJobStatus.QUEUED
    progress_pct: float = 0.0
    progress_detail: str = ""
    seed: int = 0
    elapsed_sec: float = 0.0
    error_message: str = ""
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
