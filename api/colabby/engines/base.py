"""Base interface and registry for pluggable Colab runtime engines."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..schemas import EngineType, ModelRecord


class EngineRunner(ABC):
    """Generates remote startup scripts for an inference engine on Colab."""

    engine_type: EngineType
    health_path: str = "/v1/models"

    @abstractmethod
    def build_launch_script(
        self,
        *,
        model: ModelRecord,
        context_length: int,
        remote_port: int,
        use_drive_cache: bool,
        save_to_drive: bool,
        drive_helpers_sh: str,
        hf_token: str = "",
    ) -> str:
        """Return a remote bash script that prepares, loads, and serves the model."""


def get_engine_runner(engine: EngineType) -> EngineRunner:
    """Instantiate the EngineRunner for `engine`."""
    from .comfyui import ComfyUiRunner
    from .llamacpp import LlamaCppRunner
    from .maya import MayaRunner
    from .vllm import VllmRunner

    match engine:
        case EngineType.MAYA:
            return MayaRunner()
        case EngineType.LLAMACPP:
            return LlamaCppRunner()
        case EngineType.VLLM:
            return VllmRunner()
        case EngineType.COMFYUI:
            return ComfyUiRunner()
