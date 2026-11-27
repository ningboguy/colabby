"""Unit tests for Hugging Face URL parsing, metadata auto-prefill, and custom ComfyUI models."""

from __future__ import annotations

from pathlib import Path
import socket

from fastapi.testclient import TestClient
import pytest

from colabby.colab.mock_provider import MockColabProvider
from colabby.config import Settings
from colabby.hf_inspect import infer_model_metadata, parse_hf_url
from colabby.main import create_app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_parse_hf_url_variants() -> None:
    assert parse_hf_url(
        "https://huggingface.co/f23gg/Krea-2-NSFW-V5?not-for-all-audiences=true"
    ) == (
        "f23gg/Krea-2-NSFW-V5",
        None,
    )
    assert parse_hf_url(
        "https://huggingface.co/Comfy-Org/Krea-2/blob/main/diffusion_models/krea2_turbo_fp8_scaled.safetensors"
    ) == (
        "Comfy-Org/Krea-2",
        "diffusion_models/krea2_turbo_fp8_scaled.safetensors",
    )
    assert parse_hf_url("Qwen/Qwen3-32B-GGUF") == ("Qwen/Qwen3-32B-GGUF", None)

    with pytest.raises(ValueError):
        parse_hf_url("https://example.com/foo/bar")


def test_infer_model_metadata_lora_gguf_and_vllm() -> None:
    lora_meta = infer_model_metadata(
        "f23gg/Krea-2-NSFW-V5",
        {
            "pipeline_tag": "text-to-image",
            "tags": ["diffusers", "text-to-image", "lora", "base_model:krea/Krea-2-Raw"],
            "cardData": {
                "base_model": "krea/Krea-2-Raw",
                "instance_prompt": "Candid flash photo, Amateur phone photo",
            },
            "siblings": [
                {"rfilename": "README.md", "size": 1000},
                {"rfilename": "Verite_realism.safetensors", "size": 457_669_939},
            ],
            "usedStorage": 457_669_939,
        },
    )
    assert lora_meta["slug"] == "krea-2-nsfw-v5"
    assert lora_meta["engine"] == "comfyui"
    assert lora_meta["is_lora"] is True
    assert lora_meta["base_model"] == "krea/Krea-2-Raw"
    assert lora_meta["selected_file"] == "Verite_realism.safetensors"
    assert lora_meta["instance_prompt"] == "Candid flash photo, Amateur phone photo"

    gguf_meta = infer_model_metadata(
        "bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF",
        {
            "tags": ["gguf"],
            "siblings": [
                {"rfilename": "DeepSeek-R1-Q4_K_M.gguf", "size": 21_367_462_297},
                {"rfilename": "DeepSeek-R1-Q8_0.gguf", "size": 34_800_000_000},
            ],
        },
    )
    assert gguf_meta["engine"] == "llamacpp"
    assert gguf_meta["recommended_gpu"] == "L4"
    assert gguf_meta["engine_config"]["gguf_pattern"] == "*Q4_K_M*.gguf"


def test_custom_comfyui_model_can_be_added(tmp_path: Path) -> None:
    catalog = Path(__file__).resolve().parent.parent / "catalog" / "models.yaml"
    cfg = Settings(
        colabby_data_dir=str(tmp_path / "data"),
        gpu_real_enabled=False,
        tunnel_local_port=_free_port(),
        catalog_path=str(catalog),
        colabby_dsh_home=str(tmp_path / "dsh"),
        web_dist_dir=str(tmp_path / "no-dist"),
    )
    app = create_app(cfg, provider_override=MockColabProvider(step_delay_sec=0.01))
    with TestClient(app) as client:
        res = client.post(
            "/api/models",
            json={
                "slug": "my-custom-sd",
                "name": "My Custom Comfy Model",
                "hf_repo": "Comfy-Org/Krea-2",
                "engine": "comfyui",
                "recommended_gpu": "L4",
                "size_gb": 17.4,
            },
        )
        assert res.status_code == 200
        assert res.json()["model"]["engine"] == "comfyui"
