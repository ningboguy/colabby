"""End-to-end tests for ComfyUI Image & Video Studio queue, uploads, single-GPU guard, and /v1/images/generations."""

from __future__ import annotations

import base64
from pathlib import Path
import socket
import time

from fastapi.testclient import TestClient
import pytest

from colabby.colab.mock_provider import MockColabProvider
from colabby.colab.tunnel import _make_mock_png_bytes
from colabby.config import Settings
from colabby.main import create_app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_settings(tmp_path: Path) -> Settings:
    catalog = Path(__file__).resolve().parent.parent / "catalog" / "models.yaml"
    return Settings(
        colabby_data_dir=str(tmp_path / "data"),
        gpu_real_enabled=False,
        tunnel_local_port=_free_port(),
        catalog_path=str(catalog),
        colabby_dsh_home=str(tmp_path / "dsh"),
        web_dist_dir=str(tmp_path / "no-dist"),
    )


def _wait_job_done(client: TestClient, job_id: str) -> dict[str, object]:
    job: dict[str, object] = {}
    for _ in range(80):
        resp = client.get(f"/api/media/jobs/{job_id}")
        assert resp.status_code == 200
        job = resp.json()["job"]
        if job["status"] in ("completed", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"Media job {job_id} did not finish: {job}")


def test_media_workflows_and_uploads(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg, provider_override=MockColabProvider(step_delay_sec=0.01))

    with TestClient(app) as client:
        wf = client.get("/api/media/workflows")
        assert wf.status_code == 200
        presets = wf.json()["workflows"]
        assert presets[0]["id"] == "flux-schnell-t2i"
        preset_ids = {p["id"] for p in presets}
        assert {
            "flux-dev-t2i",
            "flux-dev-i2i",
            "ltx-video-t2v",
            "ltx-video-i2v",
            "custom-comfyui",
        }.issubset(preset_ids)

        # Reject non-image extensions and empty payloads
        bad = client.post(
            "/api/media/uploads",
            files={"file": ("bad.txt", b"hello", "text/plain")},
        )
        assert bad.status_code == 400

        # Valid PNG upload
        png = _make_mock_png_bytes(16, 16)
        up = client.post(
            "/api/media/uploads",
            files={"file": ("ref.png", png, "image/png")},
        )
        assert up.status_code == 200
        fname = up.json()["filename"]
        fetched = client.get(f"/api/media/uploads/{fname}")
        assert fetched.status_code == 200
        assert fetched.content == png


def test_media_run_once_and_single_gpu_conflict(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg, provider_override=MockColabProvider(step_delay_sec=0.01))

    with TestClient(app) as client:
        # Start an LLM session first
        s_resp = client.post("/api/sessions/start", json={"model_slug": "qwen3-32b-q4km"})
        assert s_resp.status_code == 200
        llm_sid = s_resp.json()["session"]["id"]

        for _ in range(50):
            if client.get(f"/api/sessions/{llm_sid}").json()["session"]["status"] == "running":
                break
            time.sleep(0.05)

        # Enqueuing media without confirmation must return 409 Conflict
        conflict = client.post(
            "/api/media/jobs",
            json={"workflow_id": "flux-schnell-t2i", "prompt": "a neon fox", "run_once": True},
        )
        assert conflict.status_code == 409

        # Confirming stop_active_llm=True stops the LLM and completes run_once FLUX job
        created = client.post(
            "/api/media/jobs",
            json={
                "workflow_id": "flux-schnell-t2i",
                "prompt": "a neon fox",
                "run_once": True,
                "stop_active_llm": True,
            },
        )
        assert created.status_code == 200
        job_id = created.json()["job"]["id"]

        done = _wait_job_done(client, job_id)
        assert done["status"] == "completed"
        outputs = done["output_files"]
        assert isinstance(outputs, list) and len(outputs) == 1
        assert str(outputs[0]).endswith(".png")

        # File endpoint serves valid PNG bytes
        img = client.get(f"/api/media/files/{job_id}/{outputs[0]}")
        assert img.status_code == 200
        assert img.content.startswith(b"\x89PNG")

        # Run-once auto-stopped GPU back to 0.00 CU/hr
        status = client.get("/api/system/status").json()
        assert status["active_gpu_session"] is None
        assert status["cu_rate_hourly"] == 0.0


def test_media_continue_warm_reuse_and_openai_images(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg, provider_override=MockColabProvider(step_delay_sec=0.01))

    with TestClient(app) as client:
        # 1. Start FLUX-dev T2I with run_once=False (keep warm for follow-up jobs)
        j1 = client.post(
            "/api/media/jobs",
            json={
                "workflow_id": "flux-dev-t2i",
                "prompt": "misty mountain temple",
                "run_once": False,
            },
        ).json()["job"]
        done1 = _wait_job_done(client, j1["id"])
        assert done1["status"] == "completed"
        sid1 = done1["session_id"]
        assert sid1

        # Session stays running warm
        sess_after_1 = client.get(f"/api/sessions/{sid1}").json()["session"]
        assert sess_after_1["status"] == "running"

        # 2. Second FLUX-dev job (I2I with uploaded image) reuses the SAME warm session
        png = _make_mock_png_bytes(16, 16)
        up = client.post(
            "/api/media/uploads", files={"file": ("start.png", png, "image/png")}
        ).json()
        j2 = client.post(
            "/api/media/jobs",
            json={
                "workflow_id": "flux-dev-i2i",
                "prompt": "oil painting style",
                "input_image": up["filename"],
                "run_once": False,
            },
        ).json()["job"]
        done2 = _wait_job_done(client, j2["id"])
        assert done2["status"] == "completed"
        assert done2["session_id"] == sid1

        # 3. Switching to LTX-Video I2V completes and downloads a WebM file
        j3 = client.post(
            "/api/media/jobs",
            json={
                "workflow_id": "ltx-video-i2v",
                "prompt": "camera slowly dollies forward",
                "input_image": up["filename"],
                "run_once": True,
            },
        ).json()["job"]
        done3 = _wait_job_done(client, j3["id"])
        assert done3["status"] == "completed"
        v_files = done3["output_files"]
        assert isinstance(v_files, list) and str(v_files[0]).endswith(".webm")

        # 4. OpenAI-compatible /v1/images/generations returns valid b64_json PNG
        oai = client.post(
            "/v1/images/generations",
            json={"prompt": "minimalist studio lamp", "size": "512x512"},
        )
        assert oai.status_code == 200
        b64 = oai.json()["data"][0]["b64_json"]
        assert base64.b64decode(b64).startswith(b"\x89PNG")


def test_krea2_workflows_and_lora_compilation_and_mock_job(tmp_path: Path) -> None:
    from colabby.media.workflows import compile_comfyui_prompt, get_workflow_preset
    from colabby.schemas import CreateMediaJobRequest

    turbo = get_workflow_preset("krea2-turbo-t2i")
    raw = get_workflow_preset("krea2-raw-t2i")
    assert turbo is not None and raw is not None

    req = CreateMediaJobRequest(
        workflow_id="krea2-raw-t2i",
        prompt="九十年代街拍模特直闪人像",
        steps=24,
        cfg=3.5,
        lora_repo="https://huggingface.co/f23gg/Krea-2-NSFW-V5?not-for-all-audiences=true",
        lora_filename="Verite_realism.safetensors",
        lora_strength=0.9,
    )
    graph = compile_comfyui_prompt(raw, req, seed=42, lora_name="Verite_realism.safetensors")
    assert graph["1"]["class_type"] == "UNETLoader"
    assert graph["1"]["inputs"]["unet_name"] == "krea2_raw_fp8_scaled.safetensors"
    assert graph["2"]["class_type"] == "CLIPLoader"
    assert graph["2"]["inputs"]["type"] == "krea2"
    assert graph["5"]["class_type"] == "ConditioningZeroOut"
    assert graph["6"]["class_type"] == "EmptyLatentImage"
    assert graph["50"]["class_type"] == "LoraLoaderModelOnly"
    assert graph["50"]["inputs"]["lora_name"] == "Verite_realism.safetensors"
    assert graph["7"]["inputs"]["model"] == ["50", 0]

    # End-to-end mock job with Krea-2 Raw + LoRA URL
    cfg = _make_settings(tmp_path)
    app = create_app(cfg, provider_override=MockColabProvider(step_delay_sec=0.01))
    with TestClient(app) as client:
        res = client.post(
            "/api/media/jobs",
            json={
                "workflow_id": "krea2-raw-t2i",
                "prompt": "九十年代街拍模特",
                "lora_repo": "https://huggingface.co/f23gg/Krea-2-NSFW-V5?not-for-all-audiences=true",
                "lora_filename": "Verite_realism.safetensors",
                "lora_strength": 0.9,
                "run_once": True,
            },
        )
        assert res.status_code == 200
        done = _wait_job_done(client, res.json()["job"]["id"])
        assert done["status"] == "completed"
        assert str(done["output_files"][0]).endswith(".png")


def test_qwen_image_2_1_workflows_compilation_and_mock_job(tmp_path: Path) -> None:
    from colabby.media.workflows import compile_comfyui_prompt, get_workflow_preset
    from colabby.schemas import CreateMediaJobRequest

    t2i = get_workflow_preset("qwen-image-2.1-t2i")
    edit = get_workflow_preset("qwen-image-2.1-edit")
    rgba = get_workflow_preset("qwen-image-2.1-rgba")
    assert t2i is not None and edit is not None and rgba is not None

    # 1. Text-to-Image graph
    t2i_req = CreateMediaJobRequest(
        workflow_id="qwen-image-2.1-t2i",
        prompt="A small red ceramic teapot on a wooden table",
        width=2048,
        height=1152,
        steps=40,
        cfg=1.0,
    )
    t2i_graph = compile_comfyui_prompt(t2i, t2i_req, seed=42)
    assert t2i_graph["1"]["inputs"]["unet_name"] == "qwen_image_2.1_int8_convrot.safetensors"
    assert t2i_graph["2"]["inputs"]["clip_name"] == "qwen3vl_8b_int8_convrot.safetensors"
    assert t2i_graph["2"]["inputs"]["type"] == "qwen_image"
    assert t2i_graph["3"]["inputs"]["vae_name"] == "qwen_image_2.1_vae_bf16.safetensors"
    assert t2i_graph["4"]["class_type"] == "TextEncodeQwenImage21"
    assert t2i_graph["5"]["inputs"]["width"] == 2048
    assert t2i_graph["5"]["inputs"]["height"] == 1152
    assert t2i_graph["6"]["inputs"]["latent_image"] == ["5", 0]

    # 2. Instruction Edit graph requires uploaded image and wires QwenImage21Cache + denoise=1.0
    edit_req = CreateMediaJobRequest(
        workflow_id="qwen-image-2.1-edit",
        prompt="Change the red teapot in <image1> to cobalt blue",
        steps=40,
        cfg=1.0,
    )
    with pytest.raises(ValueError, match="uploaded input image"):
        compile_comfyui_prompt(edit, edit_req, seed=7)

    edit_graph = compile_comfyui_prompt(edit, edit_req, seed=7, uploaded_image_name="ref.png")
    assert edit_graph["9"]["class_type"] == "LoadImage"
    assert edit_graph["9"]["inputs"]["image"] == "ref.png"
    assert edit_graph["11"]["class_type"] == "QwenImage21Cache"
    assert edit_graph["4"]["inputs"]["vae"] == ["3", 0]
    assert edit_graph["4"]["inputs"]["images.image_1"] == ["9", 0]
    assert edit_graph["6"]["inputs"]["model"] == ["11", 0]
    assert edit_graph["6"]["inputs"]["latent_image"] == ["4", 2]
    assert edit_graph["6"]["inputs"]["denoise"] == 1.0

    # 3. Transparent RGBA graph injects RGBA transparency guidance when omitted
    rgba_req = CreateMediaJobRequest(
        workflow_id="qwen-image-2.1-rgba",
        prompt="A red ceramic teapot",
        steps=40,
        cfg=1.0,
    )
    rgba_graph = compile_comfyui_prompt(rgba, rgba_req, seed=9)
    assert "RGBA" in rgba_graph["4"]["inputs"]["prompt"]
    assert "transparent background" in rgba_graph["4"]["inputs"]["prompt"]

    # 4. End-to-end mock job for Qwen-Image-2.1 T2I
    cfg = _make_settings(tmp_path)
    app = create_app(cfg, provider_override=MockColabProvider(step_delay_sec=0.01))
    with TestClient(app) as client:
        res = client.post(
            "/api/media/jobs",
            json={
                "workflow_id": "qwen-image-2.1-t2i",
                "prompt": "quiet documentary photograph of a neighborhood laundromat",
                "run_once": True,
            },
        )
        assert res.status_code == 200
        done = _wait_job_done(client, res.json()["job"]["id"])
        assert done["status"] == "completed"
        assert str(done["output_files"][0]).endswith(".png")
