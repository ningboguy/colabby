"""Tests for Maya, llama.cpp, and vLLM remote launch script generation."""

from __future__ import annotations

import ast
from pathlib import Path
import re

import pytest

from colabby.config import Settings
from colabby.db import Database
from colabby.drive.prep_worker import PrepWorker
from colabby.drive.vault import DriveVault
from colabby.engines.base import get_engine_runner
from colabby.schemas import EngineType, GpuTier, ModelRecord, StoragePolicy


def _maya_model() -> ModelRecord:
    return ModelRecord(
        slug="glm-5.3-flash-2.51bpw",
        name="GLM-5.3-Flash 2.51bpw",
        hf_repo="MikeRoz/GLM-5.3-Flash-Uncensored-2.51bpw-h6-exl3",
        engine=EngineType.MAYA,
        recommended_gpu=GpuTier.G4,
        size_gb=98.1,
        min_vram_gb=96,
        default_ctx=131072,
        max_ctx=262144,
        storage_policy=StoragePolicy.DRIVE_CACHED,
        engine_config={
            "spec_min_p": 0.95,
            "drafter_repo": "Anbeeld/GLM-5.3-Flash-DFlash2-GGUF",
            "drafter_file": "GLM-5.3-Flash-DFlash2-Q4_K_M.gguf",
        },
    )


def test_maya_script_131k_vs_262k_and_colab_gotchas() -> None:
    runner = get_engine_runner(EngineType.MAYA)
    model = _maya_model()

    script_131k = runner.build_launch_script(
        model=model,
        context_length=131072,
        remote_port=8090,
        use_drive_cache=True,
        save_to_drive=True,
        drive_helpers_sh="# drive helpers",
    )
    assert "/usr/local/cuda/bin" in script_131k
    assert "127.0.0.1:8090/v1/models" in script_131k
    assert '"k8v4"' in script_131k
    assert "MAYA_GLM_CPU_LANE" in script_131k
    assert "bins/maya-sm120" in script_131k

    script_262k = runner.build_launch_script(
        model=model,
        context_length=262144,
        remote_port=8090,
        use_drive_cache=False,
        save_to_drive=False,
        drive_helpers_sh="",
    )
    assert '"int8"' in script_262k
    assert '"--kv-resident"' in script_262k
    assert "colabby_drive_pull" not in script_262k


def test_llamacpp_and_vllm_scripts_and_comfyui_held() -> None:
    llama_runner = get_engine_runner(EngineType.LLAMACPP)
    llama_model = ModelRecord(
        slug="qwen3-32b-q4km",
        name="Qwen3 32B",
        hf_repo="Qwen/Qwen3-32B-GGUF",
        engine=EngineType.LLAMACPP,
        recommended_gpu=GpuTier.L4,
        engine_config={"gguf_pattern": "*Q4_K_M*.gguf"},
    )
    llama_script = llama_runner.build_launch_script(
        model=llama_model,
        context_length=65536,
        remote_port=8090,
        use_drive_cache=True,
        save_to_drive=True,
        drive_helpers_sh="# helpers",
    )
    assert "llama-server" in llama_script
    assert "--port 8090" in llama_script
    assert "*Q4_K_M*.gguf" in llama_script
    assert "ldconfig -n /content/llama.cpp/build/bin" in llama_script
    assert "LD_LIBRARY_PATH=" in llama_script
    assert "--cache-type-k q8_0" in llama_script
    assert "SRV_PID=$!" in llama_script
    assert "-ngl 99" not in llama_script
    assert "HF_HUB_DISABLE_PROGRESS_BARS=1" in llama_script
    assert "bins/llamacpp-sm$GPU_CC" in llama_script
    assert '-DCMAKE_CUDA_ARCHITECTURES="$GPU_CC"' in llama_script
    assert "-DGGML_NATIVE=OFF" in llama_script
    assert '-j "$BUILD_JOBS"' in llama_script
    assert "-j 16" not in llama_script
    assert "api.github.com/repos/ggml-org/llama.cpp/releases" in llama_script
    assert llama_script.index('colabby_drive_pull "$BIN_CACHE_KEY"') < llama_script.index(
        "api.github.com/repos/ggml-org/llama.cpp/releases"
    )
    assert llama_script.index(
        "api.github.com/repos/ggml-org/llama.cpp/releases"
    ) < llama_script.index("apt-get -qq update")

    vllm_runner = get_engine_runner(EngineType.VLLM)
    vllm_model = ModelRecord(
        slug="qwen3-32b-fp8-vllm",
        name="Qwen3 FP8",
        hf_repo="Qwen/Qwen3-32B-FP8",
        engine=EngineType.VLLM,
        recommended_gpu=GpuTier.G4,
        engine_config={"quantization": "fp8"},
    )
    vllm_script = vllm_runner.build_launch_script(
        model=vllm_model,
        context_length=65536,
        remote_port=8090,
        use_drive_cache=True,
        save_to_drive=False,
        drive_helpers_sh="# helpers",
    )
    assert "vllm serve" in vllm_script
    assert "--quantization fp8" in vllm_script
    assert "--enable-prefix-caching" in vllm_script

    comfy_runner = get_engine_runner(EngineType.COMFYUI)
    comfy_model = ModelRecord(
        slug="flux1-schnell-fp8",
        name="FLUX.1-schnell",
        hf_repo="Comfy-Org/flux1-schnell",
        engine=EngineType.COMFYUI,
        recommended_gpu=GpuTier.T4,
        engine_config={
            "weights": [
                {
                    "subfolder": "checkpoints",
                    "hf_repo": "Comfy-Org/flux1-schnell",
                    "filename": "flux1-schnell-fp8.safetensors",
                }
            ]
        },
    )
    comfy_script = comfy_runner.build_launch_script(
        model=comfy_model,
        context_length=4096,
        remote_port=8188,
        use_drive_cache=True,
        save_to_drive=True,
        drive_helpers_sh="# helpers",
    )
    assert comfy_runner.health_path == "/system_stats"
    assert "--port 8188" in comfy_script
    assert "127.0.0.1:8188/system_stats" in comfy_script
    assert "colabby_drive_pull" in comfy_script
    assert "HF_HUB_DISABLE_PROGRESS_BARS=1" in comfy_script
    assert "SRV_PID=$!" in comfy_script
    assert "/content/ComfyUI/models/checkpoints" in comfy_script
    # `--normalvram` was removed from upstream ComfyUI's argparser; default is normal VRAM.
    assert "--normalvram" not in comfy_script


def test_inline_python_heredocs_parse_cleanly(tmp_path: Path) -> None:
    """Verify every embedded Python heredoc parses without SyntaxError."""
    cfg = Settings(colabby_data_dir=str(tmp_path / "data"), gpu_real_enabled=False)
    db = Database(cfg.db_path)
    vault = DriveVault(
        db=db,
        rclone_bin="rclone",
        remote="gdrive",
        root_folder="Colabby",
        gpu_real_enabled=False,
    )
    prep = PrepWorker(vault)
    heredoc_re = re.compile(r"python3 - <<'PY'\n(.*?)\nPY", re.DOTALL)

    samples = [
        _maya_model(),
        ModelRecord(
            slug="deepseek-r1-distill-qwen-32b-q4km",
            name="DeepSeek-R1 32B",
            hf_repo="bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF",
            engine=EngineType.LLAMACPP,
            recommended_gpu=GpuTier.L4,
            engine_config={"gguf_pattern": "*Q4_K_M*.gguf"},
        ),
        ModelRecord(
            slug="qwen3-32b-fp8-vllm",
            name="Qwen3 FP8",
            hf_repo="Qwen/Qwen3-32B-FP8",
            engine=EngineType.VLLM,
            recommended_gpu=GpuTier.G4,
        ),
        ModelRecord(
            slug="flux1-schnell-fp8",
            name="FLUX.1-schnell",
            hf_repo="Comfy-Org/flux1-schnell",
            engine=EngineType.COMFYUI,
            recommended_gpu=GpuTier.T4,
            engine_config={
                "weights": [
                    {
                        "subfolder": "checkpoints",
                        "hf_repo": "Comfy-Org/flux1-schnell",
                        "filename": "flux1-schnell-fp8.safetensors",
                    }
                ]
            },
        ),
    ]

    for model in samples:
        runner = get_engine_runner(model.engine)
        scripts = [
            runner.build_launch_script(
                model=model,
                context_length=32768,
                remote_port=8090,
                use_drive_cache=True,
                save_to_drive=True,
                drive_helpers_sh="# helpers",
            ),
            prep.build_prep_script(model),
        ]
        for script in scripts:
            blocks = heredoc_re.findall(script)
            assert blocks, f"Expected inline Python block in script for {model.slug}"
            for block in blocks:
                ast.parse(block)
                assert "= null" not in block, f"JSON null leaked into Python block for {model.slug}"


def test_drive_vault_remote_helpers_use_pure_python_drive_v3(tmp_path: Path) -> None:
    """Verify remote Drive helpers use pure Python Drive v3 API instead of rclone inside Colab."""
    import io
    import json
    import subprocess
    import sys
    import types
    import urllib.error
    import urllib.parse

    from colabby.drive.vault import _DRIVE_AUTH_EXIT_CODE, _REMOTE_DRIVE_HELPER_PY
    from colabby.orchestrator import parse_transfer_progress

    ast.parse(_REMOTE_DRIVE_HELPER_PY)

    rclone_conf = tmp_path / "rclone.conf"
    rclone_conf.write_text(
        '[gdrive]\ntype = drive\nclient_id = cid-1\nclient_secret = csec-1\n'
        'token = {"access_token":"tok-old","refresh_token":"ref-1","expiry":"2020-01-01T00:00:00Z"}\n',
        encoding="utf-8",
    )

    cfg = Settings(colabby_data_dir=str(tmp_path / "data"), gpu_real_enabled=True)
    db = Database(cfg.db_path)
    vault = DriveVault(
        db=db,
        rclone_bin="rclone",
        remote="gdrive",
        root_folder="Colabby",
        gpu_real_enabled=True,
    )
    oauth = vault.extract_remote_oauth_config(rclone_conf)
    assert oauth is not None
    assert oauth["client_id"] == "cid-1"
    assert oauth["refresh_token"] == "ref-1"

    helpers = vault.build_remote_sync_helpers()
    assert "rclone.org/install.sh" not in helpers
    assert "rclone copy" not in helpers
    assert "rclone lsf" not in helpers
    assert "/tmp/colabby_drive.py" in helpers
    assert "rclone config reconnect gdrive:" in helpers
    syntax = subprocess.run(["bash", "-n"], input=helpers, capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    # Execute the generated Drive v3 helper in-process against an offline mock opener (no sockets).
    mod = types.ModuleType("colabby_drive_test")
    exec(
        _REMOTE_DRIVE_HELPER_PY.replace(
            "UPLOAD_CHUNK_BYTES = 16 * 1024 * 1024", "UPLOAD_CHUNK_BYTES = 4"
        ),
        mod.__dict__,
    )

    next_id = [1]
    items: dict[str, dict[str, object]] = {}
    sessions: dict[str, dict[str, object]] = {}
    fail_auth = [False]

    class _FakeResp(io.BytesIO):
        def __init__(self, status: int, body: bytes, headers: dict[str, str] | None = None) -> None:
            super().__init__(body)
            self.status = status
            self.headers = headers or {}

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    def _fake_open(req: object, timeout: float = 30) -> _FakeResp:
        del timeout
        url: str = getattr(req, "full_url")
        method: str = getattr(req, "get_method")()
        raw: bytes = getattr(req, "data") or b""
        hdrs: dict[str, str] = {k.lower(): v for k, v in getattr(req, "header_items")()}
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/token":
            if fail_auth[0]:
                raise urllib.error.HTTPError(
                    url, 400, "Bad Request", {}, io.BytesIO(b'{"error":"invalid_grant"}')  # type: ignore[arg-type]
                )
            return _FakeResp(200, b'{"access_token":"tok-fresh","expires_in":3600}')

        if method == "POST" and parsed.path == "/drive/v3/files":
            meta = json.loads(raw.decode("utf-8"))
            nid = f"id-{next_id[0]}"
            next_id[0] += 1
            items[nid] = {
                "id": nid,
                "name": meta["name"],
                "mimeType": meta["mimeType"],
                "parents": meta["parents"],
                "data": b"",
            }
            return _FakeResp(200, json.dumps({"id": nid}).encode("utf-8"))

        if method == "POST" and parsed.path == "/upload/drive/v3/files":
            meta = json.loads(raw.decode("utf-8"))
            sid = f"sess-{next_id[0]}"
            next_id[0] += 1
            sessions[sid] = {"parent": meta["parents"][0], "name": meta["name"], "buf": bytearray()}
            return _FakeResp(200, b"", {"Location": f"https://mock.drive/upload/session/{sid}"})

        if method == "PUT" and parsed.path.startswith("/upload/session/"):
            sid = parsed.path.rsplit("/", 1)[-1]
            sess = sessions[sid]
            buf: bytearray = sess["buf"]  # type: ignore[assignment]
            cr = hdrs.get("content-range", "")
            if not cr:
                total = 0
                end = -1
            else:
                rng_part, total_str = cr.replace("bytes ", "").split("/")
                start_str, end_str = rng_part.split("-")
                total = int(total_str)
                end = int(end_str)
                assert int(start_str) == len(buf)
                buf.extend(raw)
            if total == 0 or end + 1 >= total:
                nid = f"file-{next_id[0]}"
                next_id[0] += 1
                items[nid] = {
                    "id": nid,
                    "name": sess["name"],
                    "mimeType": "application/octet-stream",
                    "parents": [sess["parent"]],
                    "data": bytes(buf),
                }
                return _FakeResp(200, json.dumps({"id": nid}).encode("utf-8"))
            raise urllib.error.HTTPError(
                url,
                308,
                "Resume Incomplete",
                {"Range": f"bytes=0-{len(buf) - 1}"},  # type: ignore[arg-type]
                io.BytesIO(b""),
            )

        if method == "GET" and parsed.path.startswith("/drive/v3/files/") and qs.get("alt") == ["media"]:
            fid = parsed.path.rsplit("/", 1)[-1]
            data: bytes = items[fid]["data"]  # type: ignore[assignment]
            return _FakeResp(200, data)

        if method == "GET" and parsed.path == "/drive/v3/files":
            q = (qs.get("q") or [""])[0]
            m_parent = re.search(r"'([^']+)' in parents", q)
            m_name = re.search(r"name = '([^']+)'", q)
            want_folder = "application/vnd.google-apps.folder" in q
            parent_id = m_parent.group(1) if m_parent else ""
            want_name = m_name.group(1) if m_name else None
            matched = []
            for it in items.values():
                if parent_id not in it["parents"]:  # type: ignore[operator]
                    continue
                if want_name is not None and it["name"] != want_name:
                    continue
                if want_folder and it["mimeType"] != "application/vnd.google-apps.folder":
                    continue
                data_bytes: bytes = it["data"]  # type: ignore[assignment]
                matched.append(
                    {
                        "id": it["id"],
                        "name": it["name"],
                        "mimeType": it["mimeType"],
                        "size": str(len(data_bytes)),
                    }
                )
            return _FakeResp(200, json.dumps({"files": matched}).encode("utf-8"))

        raise AssertionError(f"Unexpected mock request: {method} {url}")

    mod.urllib.request.urlopen = _fake_open  # type: ignore[attr-defined]
    mod._NO_REDIRECT_OPENER.open = _fake_open  # type: ignore[attr-defined]

    oauth_file = tmp_path / "drive_oauth.json"
    oauth_file.write_text(
        json.dumps(
            {
                **oauth,
                "api_base": "https://mock.drive",
                "token_url": "https://mock.drive/token",
            }
        ),
        encoding="utf-8",
    )

    def _run_helper(*args: str) -> tuple[int, str]:
        old_argv = sys.argv
        old_stdout = sys.stdout
        buf = io.StringIO()
        sys.argv = ["colabby_drive.py", *args]
        sys.stdout = buf
        try:
            rc = int(mod.main())
        finally:
            sys.argv = old_argv
            sys.stdout = old_stdout
        return rc, buf.getvalue()

    # 1. exists returns 1 before upload
    rc_missing, _ = _run_helper("exists", str(oauth_file), "Colabby", "models/demo")
    assert rc_missing == 1

    # 2. push multi-chunk (308) file + empty file + nested file
    src_dir = tmp_path / "src"
    (src_dir / "sub").mkdir(parents=True)
    (src_dir / "weights.bin").write_bytes(b"0123456789abcdef")
    (src_dir / "empty.txt").write_bytes(b"")
    (src_dir / "sub" / "meta.json").write_text('{"ok":true}', encoding="utf-8")

    rc_push, out_push = _run_helper("push", str(oauth_file), "Colabby", str(src_dir), "models/demo")
    assert rc_push == 0
    assert any(parse_transfer_progress(line) for line in out_push.splitlines())

    # 3. exists now returns 0
    rc_found, _ = _run_helper("exists", str(oauth_file), "Colabby", "models/demo")
    assert rc_found == 0

    # 4. pull restores exact contents
    dst_dir = tmp_path / "dst"
    rc_pull, out_pull = _run_helper("pull", str(oauth_file), "Colabby", "models/demo", str(dst_dir))
    assert rc_pull == 0
    assert any(parse_transfer_progress(line) for line in out_pull.splitlines())
    assert (dst_dir / "weights.bin").read_bytes() == b"0123456789abcdef"
    assert (dst_dir / "empty.txt").read_bytes() == b""
    assert (dst_dir / "sub" / "meta.json").read_text(encoding="utf-8") == '{"ok":true}'

    # 5. expired/revoked OAuth returns _DRIVE_AUTH_EXIT_CODE (41)
    fail_auth[0] = True
    rc_auth, _ = _run_helper("exists", str(oauth_file), "Colabby", "models/demo")
    assert rc_auth == _DRIVE_AUTH_EXIT_CODE


def test_llamacpp_ephemeral_skips_drive_cache_completely() -> None:
    """Verify ephemeral llama.cpp launches never invoke Drive restore or push."""
    import subprocess

    runner = get_engine_runner(EngineType.LLAMACPP)
    model = ModelRecord(
        slug="qwen4-35b-a3b-obliterated",
        name="Qwen4 35B",
        hf_repo="OBLITERATUS/Qwen4-35B-A3B-OBLITERATED",
        engine=EngineType.LLAMACPP,
        recommended_gpu=GpuTier.A100,
        storage_policy=StoragePolicy.EPHEMERAL_HF,
        engine_config={"gguf_pattern": "*Q4_K_M*.gguf"},
    )
    script = runner.build_launch_script(
        model=model,
        context_length=32768,
        remote_port=8090,
        use_drive_cache=False,
        save_to_drive=False,
        drive_helpers_sh="# SHOULD_NOT_APPEAR",
    )
    assert "SHOULD_NOT_APPEAR" not in script
    assert "colabby_drive_exists" not in script
    assert "colabby_drive_pull" not in script
    assert "colabby_drive_push" not in script
    syntax = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr


def test_parse_transfer_progress() -> None:
    """Verify HF download and rclone stats log lines parse into concise status details."""
    from colabby.orchestrator import parse_transfer_progress

    assert (
        parse_transfer_progress("[download] 5.12 GiB / 19.90 GiB (25.7%) · 184.2 MiB/s · ETA 1m22s")
        == "HF: 5.12 GiB / 19.90 GiB (25.7%) · 184.2 MiB/s · ETA 1m22s"
    )
    assert (
        parse_transfer_progress("[download] Complete: 19.90 GiB in 1m50s (185.3 MiB/s)")
        == "HF: Complete: 19.90 GiB in 1m50s (185.3 MiB/s)"
    )
    assert (
        parse_transfer_progress(
            "2026/11/26 19:00:05 NOTICE: Transferred:   1.234 GiB / 19.900 GiB, 6%, 45.123 MiB/s, ETA 6m58s"
        )
        == "Drive: 1.234 GiB / 19.900 GiB (6%) · 45.123 MiB/s · ETA 6m58s"
    )
    assert (
        parse_transfer_progress(
            "2026/11/27 01:00:01 NOTICE:     1.159 KiB / 16.053 GiB, 0%, 47 B/s, ETA 11y20w1d"
        )
        == "Drive: 1.159 KiB / 16.053 GiB (0%) · 47 B/s · ETA 11y20w1d"
    )
    assert (
        parse_transfer_progress(
            "2026/11/26 19:00:05 NOTICE: Transferred:   0 B / 0 B, -, 0 B/s, ETA -"
        )
        == "Drive: 0 B / 0 B · 0 B/s"
    )
    assert (
        parse_transfer_progress("[llamacpp] Restoring prebuilt llama-server from Drive...") is None
    )


def test_metrics_sidecar_script_parses_cleanly() -> None:
    """Verify the remote Colab metrics sidecar embeds syntactically valid Python."""
    from colabby.engines.metrics_helper import build_metrics_sidecar_block

    block = build_metrics_sidecar_block()
    match = re.search(
        r"cat <<'METRICS_PY' > /tmp/colabby_metrics\.py\n(.*?)\nMETRICS_PY", block, re.DOTALL
    )
    assert match is not None
    ast.parse(match.group(1))
    assert "http://127.0.0.1:8199/metrics" in block


def test_engine_drive_save_is_non_fatal_and_bash_valid(tmp_path: Path) -> None:
    """Verify GPU engine launch scripts warn instead of aborting on Drive upload failure."""
    import subprocess

    cfg = Settings(colabby_data_dir=str(tmp_path / "data"), gpu_real_enabled=False)
    db = Database(cfg.db_path)
    vault = DriveVault(
        db=db,
        rclone_bin="rclone",
        remote="gdrive",
        root_folder="Colabby",
        gpu_real_enabled=False,
    )
    helpers = vault.build_remote_sync_helpers()
    assert "rclone config reconnect gdrive:" in helpers
    assert "invalid_grant" in helpers
    assert "/tmp/colabby_drive.py" in helpers

    models = [
        _maya_model(),
        ModelRecord(
            slug="qwen4-35b-a3b-abliterated-gguf",
            name="Qwen4 35B GGUF",
            hf_repo="example/qwen4-gguf",
            engine=EngineType.LLAMACPP,
            recommended_gpu=GpuTier.L4,
            engine_config={"gguf_pattern": "*Q4_K_M*.gguf"},
        ),
        ModelRecord(
            slug="qwen3-32b-fp8-vllm",
            name="Qwen3 FP8",
            hf_repo="Qwen/Qwen3-32B-FP8",
            engine=EngineType.VLLM,
            recommended_gpu=GpuTier.G4,
        ),
        ModelRecord(
            slug="flux1-schnell-fp8",
            name="FLUX.1-schnell",
            hf_repo="Comfy-Org/flux1-schnell",
            engine=EngineType.COMFYUI,
            recommended_gpu=GpuTier.T4,
        ),
    ]
    for model in models:
        runner = get_engine_runner(model.engine)
        script = runner.build_launch_script(
            model=model,
            context_length=32768,
            remote_port=8090,
            use_drive_cache=True,
            save_to_drive=True,
            drive_helpers_sh=helpers,
        )
        assert "if ! colabby_drive_push " in script
        assert "Google Drive Vault upload failed; continuing with local weights." in script
        syntax = subprocess.run(
            ["bash", "-n"],
            input=script,
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax.returncode == 0, f"bash -n failed for {model.engine}: {syntax.stderr}"


@pytest.mark.asyncio
async def test_drive_vault_formats_invalid_grant_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify DriveVault surfaces an actionable reconnect hint on expired OAuth tokens."""
    from colabby.drive.vault import DriveError

    cfg = Settings(
        colabby_data_dir=str(tmp_path / "data"),
        colab_bin=str(tmp_path / "colab"),
        colab_ssh_key=str(tmp_path / "id_ed25519_colab"),
        gpu_real_enabled=True,
    )
    db = Database(cfg.db_path)
    vault = DriveVault(
        db=db,
        rclone_bin="rclone",
        remote="gdrive",
        root_folder="Colabby",
        gpu_real_enabled=True,
    )

    async def fake_run_rclone(*args: str) -> tuple[int, str, str]:
        del args
        return (
            1,
            "",
            'CRITICAL: couldn\'t fetch token: invalid_grant: maybe token expired? - try refreshing with "rclone config reconnect gdrive{_p9vl}:"',
        )

    monkeypatch.setattr(vault, "is_rclone_available", lambda: True)
    monkeypatch.setattr(vault, "_run_rclone", fake_run_rclone)

    with pytest.raises(DriveError) as exc_info:
        await vault.get_quota(force=True)
    assert "rclone config reconnect gdrive:" in str(exc_info.value)


def test_doctor_detects_expired_rclone_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Environment Doctor flags expired rclone Drive OAuth tokens in real mode."""
    import subprocess
    from colabby.doctor import run_environment_doctor

    conf = tmp_path / "rclone.conf"
    conf.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")

    cfg = Settings(
        colabby_data_dir=str(tmp_path / "data"),
        colab_bin=str(tmp_path / "colab"),
        colab_ssh_key=str(tmp_path / "id_ed25519_colab"),
        gpu_real_enabled=True,
    )
    db = Database(cfg.db_path)
    vault = DriveVault(
        db=db,
        rclone_bin="rclone",
        remote="gdrive",
        root_folder="Colabby",
        gpu_real_enabled=True,
    )
    monkeypatch.setattr(vault, "is_rclone_available", lambda: True)
    monkeypatch.setattr(vault, "find_rclone_conf", lambda: conf)

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        if "listremotes" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="gdrive:\n", stderr="")
        if "about" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr="couldn't fetch token: invalid_grant: maybe token expired?",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("colabby.doctor.subprocess.run", fake_run)

    checks = run_environment_doctor(cfg, vault)
    drive_check = next(c for c in checks if c.name == "rclone-drive")
    assert drive_check.ok is False
    assert drive_check.version == "token expired"
    assert drive_check.install_hint == "rclone config reconnect gdrive:"


def test_maya_ik2_script_dynamic_sm_dspark_ablate_and_session_cache() -> None:
    """Verify Maya IK2 builds for dynamic sm_80+, enables DSpark/ablate/session cache, and respects --parallel."""
    runner = get_engine_runner(EngineType.MAYA)
    ik2_model = ModelRecord(
        slug="inkling-2-mini-iq3s",
        name="Inkling 2 Mini Uncensored (GSQ-RCO IQ3_S)",
        hf_repo="alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF",
        engine=EngineType.MAYA,
        recommended_gpu=GpuTier.L4,
        size_gb=12.1,
        min_vram_gb=24,
        default_ctx=131072,
        max_ctx=262144,
        storage_policy=StoragePolicy.EPHEMERAL_HF,
        engine_config={
            "maya_variant": "ik2",
            "maya_repo": "https://github.com/alesha-pro/maya-inkling-mini.git",
            "gguf_file": "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
            "drafter_repo": "alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF",
            "drafter_file": "dspark-Inkling-2-Mini-Q8_0.gguf",
            "ablate_repo": "alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF",
            "ablate_file": "refusal-directions/Inkling-2-Mini-GSQ-RCO-IQ3_S-refusal-direction.gguf",
            "ablate_default": "on",
            "kv_type": "fp8",
            "draft_ctx": 65536,
            "session_cache_gb": 8,
        },
    )

    script = runner.build_launch_script(
        model=ik2_model,
        context_length=131072,
        remote_port=8090,
        use_drive_cache=True,
        save_to_drive=False,
        drive_helpers_sh="# drive helpers",
    )
    assert 'BIN_CACHE_KEY="bins/maya-ik2-sm$GPU_CC"' in script
    assert 'if [ "$GPU_CC" -lt 80 ]' in script
    assert '-DCMAKE_CUDA_ARCHITECTURES="$GPU_CC"' in script
    assert "--target maya-ik2" in script
    assert "strata_tokenizer.py" in script
    assert "dspark-Inkling-2-Mini-Q8_0.gguf" in script
    assert '"--ablate"' in script
    assert '"IK2_KV": "fp8"' in script
    assert '"IK2_DRAFT_CTX": "65536"' in script
    assert '"IK2_SESSION_CACHE_GB": "8"' in script
    assert "/content/maya-inkling-mini/serve/server.py" in script
    assert "exl3_pack.py" not in script

    # Parallel batching mode (>1) must pass --parallel and omit IK2_SESSION_CACHE_GB
    parallel_model = ik2_model.model_copy(
        update={"engine_config": {**ik2_model.engine_config, "parallel": 4}}
    )
    parallel_script = runner.build_launch_script(
        model=parallel_model,
        context_length=131072,
        remote_port=8090,
        use_drive_cache=False,
        save_to_drive=False,
        drive_helpers_sh="",
    )
    assert '"--parallel"' in parallel_script
    assert '"4"' in parallel_script
    assert "IK2_SESSION_CACHE_GB" not in parallel_script


def test_vllm_prefix_caching_opt_out() -> None:
    """Verify vLLM enables prefix caching by default and allows opt-out via engine_config."""
    vllm_runner = get_engine_runner(EngineType.VLLM)
    vllm_model = ModelRecord(
        slug="qwen3-32b-fp8-vllm",
        name="Qwen3 FP8",
        hf_repo="Qwen/Qwen3-32B-FP8",
        engine=EngineType.VLLM,
        recommended_gpu=GpuTier.G4,
        engine_config={"quantization": "fp8", "enable_prefix_caching": False},
    )
    script = vllm_runner.build_launch_script(
        model=vllm_model,
        context_length=65536,
        remote_port=8090,
        use_drive_cache=False,
        save_to_drive=False,
        drive_helpers_sh="",
    )
    assert "--enable-prefix-caching" not in script
    assert "--quantization fp8" in script
