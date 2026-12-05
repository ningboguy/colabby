"""Tests for DeepSeek Harness (`dsh`) YAML patching and Colabby MCP stdio server."""

from __future__ import annotations

from pathlib import Path
import yaml

from colabby.config import Settings
from colabby.harness.dsh import DshBridge
from colabby.harness.mcp_server import ColabbyMcpServer
from colabby.schemas import EngineType, GpuTier, ModelRecord


def test_dsh_cordis_patch_merge_preserves_existing_providers(tmp_path: Path) -> None:
    dsh_home = tmp_path / "dsh"
    patch_file = dsh_home / "profiles" / "web" / "cordis.patch.yml"
    patch_file.parent.mkdir(parents=True, exist_ok=True)
    patch_file.write_text(
        yaml.safe_dump(
            [
                {"id": "other-plugin", "config": {"foo": "bar"}},
                {
                    "id": "llm-pi-ai",
                    "config": {
                        "providers": {
                            "my-existing": {
                                "api": "openai-completions",
                                "baseURL": "https://example.com/v1",
                            }
                        }
                    },
                },
            ],
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    cfg = Settings(colabby_dsh_home=str(dsh_home), colabby_host="127.0.0.1", colabby_port=8788)
    bridge = DshBridge(cfg)
    models = [
        ModelRecord(
            slug="glm-5.3-flash-2.51bpw",
            name="GLM-5.3-Flash",
            hf_repo="MikeRoz/GLM-5.3-Flash-Uncensored-2.51bpw-h6-exl3",
            engine=EngineType.MAYA,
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

    out_path = bridge.sync_profile(models)
    assert out_path == patch_file

    parsed = yaml.safe_load(patch_file.read_text(encoding="utf-8"))
    assert parsed[0]["id"] == "other-plugin"
    providers = parsed[1]["config"]["providers"]
    assert "my-existing" in providers
    assert providers["colabby"]["displayName"] == "Colabby Local GPU"
    assert providers["colabby"]["baseURL"] == "http://127.0.0.1:8788/v1"
    assert providers["colabby"]["defaultContextWindow"] == 131072
    assert providers["colabby"]["compat"]["supportsDeveloperRole"] is False
    assert providers["colabby"]["models"] == [
        {
            "id": "glm-5.3-flash-2.51bpw",
            "name": "GLM-5.3-Flash",
            "contextWindow": 131072,
        }
    ]

    # Public dsh URL preserves tokenized query string when rewriting loopback
    pub_cfg = Settings(
        colabby_dsh_home=str(dsh_home),
        colabby_dsh_public_url="https://dsh.lukre.si",
    )
    pub_bridge = DshBridge(pub_cfg)
    pub_bridge._web_auth_url = "http://127.0.0.1:3080/?token=abc123"
    assert pub_bridge._public_web_url() == "https://dsh.lukre.si/?token=abc123"


def test_mcp_server_initialize_and_tools() -> None:
    server = ColabbyMcpServer(base_url="http://127.0.0.1:8788")

    init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "colabby-mcp"

    list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {
        "colabby_status",
        "colabby_list_models",
        "colabby_start_model",
        "colabby_set_lifecycle",
        "colabby_stop_all",
        "colabby_drive_status",
        "colabby_list_media_workflows",
        "colabby_generate_media",
        "colabby_list_media_jobs",
    }.issubset(names)

    # Monkeypatch HTTP bridge for deterministic tools/call verification
    server._http_json = lambda method, path, body=None: {"method": method, "path": path, "ok": True}  # type: ignore[method-assign]
    call_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "colabby_stop_all", "arguments": {}},
        }
    )
    assert call_resp is not None
    assert call_resp["result"]["isError"] is False
    assert "/api/sessions/kill-all" in call_resp["result"]["content"][0]["text"]
