"""Stdio JSON-RPC 2.0 MCP server exposing Colabby controls to DeepSeek Harness / agents."""

from __future__ import annotations

import json
import os
import sys
from typing import Any
import urllib.error
import urllib.request


class ColabbyMcpServer:
    """Minimal MCP stdio server bridging tool calls to Colabby's local REST API."""

    def __init__(self, base_url: str | None = None, api_key: str | None = None) -> None:
        self.base_url = (
            base_url or os.environ.get("COLABBY_URL") or "http://127.0.0.1:8788"
        ).rstrip("/")
        self.api_key = (
            api_key if api_key is not None else os.environ.get("COLABBY_API_KEY", "")
        ).strip()

    def _http_json(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers: dict[str, str] = {}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc

    @staticmethod
    def tool_definitions() -> list[dict[str, Any]]:
        """Return MCP tool schemas exposed by Colabby."""
        return [
            {
                "name": "colabby_status",
                "description": "Get active Colab GPU session, tunnel health, and CU balance/burn rate.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "colabby_list_models",
                "description": "List cataloged LLMs and whether each model is cached in Google Drive.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "colabby_start_model",
                "description": "Boot a Colab GPU session and serve a cataloged model at 127.0.0.1:8788/v1.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "model_slug": {"type": "string"},
                        "gpu_tier": {"type": "string", "enum": ["T4", "L4", "A100", "G4"]},
                        "context_length": {"type": "integer"},
                        "lifecycle_mode": {
                            "type": "string",
                            "enum": ["idle_auto_stop", "keep_running"],
                        },
                        "idle_timeout_min": {"type": "integer"},
                    },
                    "required": ["model_slug"],
                },
            },
            {
                "name": "colabby_set_lifecycle",
                "description": "Toggle keep_running vs idle_auto_stop or adjust CU/idle caps on a running session.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {"type": "string"},
                        "lifecycle_mode": {
                            "type": "string",
                            "enum": ["idle_auto_stop", "keep_running"],
                        },
                        "idle_timeout_min": {"type": "integer"},
                        "cu_budget_cap": {"type": "number"},
                    },
                    "required": ["session_id"],
                },
            },
            {
                "name": "colabby_stop_all",
                "description": "Emergency kill switch: stop all active Colab sessions and verify 0.00 CU/hr.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "colabby_drive_status",
                "description": "Inspect 2 TB Google Drive Vault quota and cached model artifacts.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "colabby_list_media_workflows",
                "description": "List available ComfyUI image and video generation presets (FLUX.1, LTX-Video, Wan 2.1).",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "colabby_generate_media",
                "description": "Enqueue an image or video generation job on Colab ComfyUI.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "workflow_id": {"type": "string", "default": "flux-schnell-t2i"},
                        "prompt": {"type": "string"},
                        "negative_prompt": {"type": "string"},
                        "gpu_tier": {"type": "string", "enum": ["T4", "L4", "A100", "G4"]},
                        "width": {"type": "integer"},
                        "height": {"type": "integer"},
                        "steps": {"type": "integer"},
                        "frames": {"type": "integer"},
                        "run_once": {"type": "boolean", "default": True},
                        "stop_active_llm": {"type": "boolean", "default": False},
                    },
                    "required": ["prompt"],
                },
            },
            {
                "name": "colabby_list_media_jobs",
                "description": "List recent image/video generation jobs and output filenames.",
                "inputSchema": {"type": "object", "properties": {}},
            },
        ]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatch an MCP `tools/call` invocation to Colabby's HTTP API."""
        match name:
            case "colabby_status":
                return self._http_json("GET", "/api/system/status")  # type: ignore[no-any-return]
            case "colabby_list_models":
                return self._http_json("GET", "/api/models")  # type: ignore[no-any-return]
            case "colabby_start_model":
                return self._http_json("POST", "/api/sessions/start", arguments)  # type: ignore[no-any-return]
            case "colabby_set_lifecycle":
                sid = str(arguments["session_id"])
                patch = {k: v for k, v in arguments.items() if k != "session_id"}
                return self._http_json("PATCH", f"/api/sessions/{sid}/lifecycle", patch)  # type: ignore[no-any-return]
            case "colabby_stop_all":
                return self._http_json("POST", "/api/sessions/kill-all", {})  # type: ignore[no-any-return]
            case "colabby_drive_status":
                return self._http_json("GET", "/api/drive/status")  # type: ignore[no-any-return]
            case "colabby_list_media_workflows":
                return self._http_json("GET", "/api/media/workflows")  # type: ignore[no-any-return]
            case "colabby_generate_media":
                return self._http_json("POST", "/api/media/jobs", arguments)  # type: ignore[no-any-return]
            case "colabby_list_media_jobs":
                return self._http_json("GET", "/api/media/jobs")  # type: ignore[no-any-return]
            case _:
                raise ValueError(f"Unknown MCP tool: {name}")

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 message and return a response dict (or None for notifications)."""
        method = req.get("method")
        req_id = req.get("id")
        if req_id is None:
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "colabby-mcp", "version": "0.1.0"},
                }
            elif method == "tools/list":
                result = {"tools": self.tool_definitions()}
            elif method == "tools/call":
                params = req.get("params") or {}
                tool_name = str(params.get("name") or "")
                args = params.get("arguments") or {}
                data = self.call_tool(tool_name, args)
                result = {
                    "content": [{"type": "text", "text": json.dumps(data, indent=2)}],
                    "isError": False,
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    def run_stdio(self) -> None:
        """Read newline-delimited JSON-RPC requests from stdin and write responses to stdout."""
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except ValueError:
                continue
            resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    ColabbyMcpServer().run_stdio()
