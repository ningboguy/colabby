"""DeepSeek Harness (`dsh`) configuration sync, web launcher, and client snippets."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit
import yaml

from ..config import Settings
from ..schemas import EngineType, ModelRecord

_NODE_VERSION_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")
_URL_RE = re.compile(r"https?://(?:127\.0\.0\.1:\d+\S*|\S+\?token=\S+)")
_DSH_MIN_NODE = (24, 22, 2)


def _parse_semver(ver_str: str) -> tuple[int, int, int] | None:
    match = _NODE_VERSION_RE.search(ver_str)
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _probe_node_dir(bin_dir: Path) -> tuple[str, tuple[int, int, int] | None, bool]:
    node_bin = bin_dir / "node"
    if not node_bin.is_file():
        return "", None, False
    proc = subprocess.run([str(node_bin), "--version"], capture_output=True, text=True, check=False)
    ver_str = proc.stdout.strip()
    has_dsh = (bin_dir / "dsh").is_file()
    return ver_str, _parse_semver(ver_str), has_dsh


def _find_compatible_node_bin_dir() -> tuple[Path | None, str, bool]:
    """Return `(bin_dir, version_str, meets_floor)` checking PATH then fnm versions."""
    node_on_path = shutil.which("node")
    best_fallback: tuple[Path | None, str, bool] = (None, "", False)
    if node_on_path:
        path_dir = Path(node_on_path).parent
        ver_str, parsed, has_dsh = _probe_node_dir(path_dir)
        meets = parsed is not None and parsed >= _DSH_MIN_NODE
        if meets and (has_dsh or shutil.which("dsh") is not None):
            return path_dir, ver_str, True
        best_fallback = (path_dir, ver_str, meets)

    fnm_root = Path("~/.local/share/fnm/node-versions").expanduser()
    if fnm_root.is_dir():
        candidates: list[tuple[bool, tuple[int, int, int], Path, str]] = []
        for entry in fnm_root.iterdir():
            bin_dir = entry / "installation" / "bin"
            ver_str, parsed, has_dsh = _probe_node_dir(bin_dir)
            if parsed is not None and parsed >= _DSH_MIN_NODE:
                candidates.append((has_dsh, parsed, bin_dir, ver_str))
        if candidates:
            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            _, _, chosen_dir, chosen_ver = candidates[0]
            return chosen_dir, chosen_ver, True

    return best_fallback


def check_node_version() -> tuple[bool, str, bool]:
    """Return `(installed, version_str, meets_dsh_floor)`."""
    bin_dir, ver_str, meets = _find_compatible_node_bin_dir()
    return (bin_dir is not None), ver_str, meets


class DshBridge:
    """Manages `$DSH_HOME/profiles/<profile>/cordis.patch.yml` and `dsh web` process."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._web_proc: subprocess.Popen[str] | None = None
        self._web_auth_url: str | None = None

    def patch_file_path(self, profile: str | None = None) -> Path:
        """Return target `cordis.patch.yml` path for `profile`."""
        prof = (profile or self.settings.colabby_dsh_profile or "web").strip()
        return self.settings.resolved_dsh_home / "profiles" / prof / "cordis.patch.yml"

    def build_provider_block(self, models: list[ModelRecord]) -> dict[str, Any]:
        """Build the `colabby` provider payload under `llm-pi-ai`."""
        llm_models = [m for m in models if m.engine != EngineType.COMFYUI]
        return {
            "displayName": "Colabby Local GPU",
            "api": "openai-completions",
            "baseURL": self.settings.local_gateway_base_url,
            "apiKeyEnv": "COLABBY_API_KEY",
            "defaultContextWindow": 131072,
            "compat": {
                "supportsStore": False,
                "supportsDeveloperRole": False,
                "maxTokensField": "max_tokens",
            },
            "models": [
                {
                    "id": m.slug,
                    "name": m.name,
                    "contextWindow": max(m.default_ctx, m.max_ctx, 131072),
                }
                for m in llm_models
            ],
        }

    def merge_patch_document(
        self, existing_doc: Any, models: list[ModelRecord]
    ) -> list[dict[str, Any]]:
        """Idempotently merge `colabby` into an existing Cordis patch YAML list."""
        entries: list[dict[str, Any]] = []
        if isinstance(existing_doc, list):
            entries = [dict(item) for item in existing_doc if isinstance(item, dict)]

        provider_block = self.build_provider_block(models)
        target_entry: dict[str, Any] | None = None
        for entry in entries:
            if entry.get("id") == "llm-pi-ai":
                target_entry = entry
                break

        if target_entry is None:
            target_entry = {"id": "llm-pi-ai", "config": {"providers": {}}}
            entries.append(target_entry)

        config = target_entry.setdefault("config", {})
        if not isinstance(config, dict):
            config = {}
            target_entry["config"] = config
        providers = config.setdefault("providers", {})
        if not isinstance(providers, dict):
            providers = {}
            config["providers"] = providers

        providers["colabby"] = provider_block
        return entries

    def preview_patch(self, models: list[ModelRecord], profile: str | None = None) -> str:
        """Render the updated `cordis.patch.yml` YAML without writing to disk."""
        path = self.patch_file_path(profile)
        existing: Any = []
        if path.exists():
            existing = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        merged = self.merge_patch_document(existing, models)
        return yaml.safe_dump(merged, sort_keys=False, allow_unicode=True)

    def sync_profile(self, models: list[ModelRecord], profile: str | None = None) -> Path:
        """Write the merged `colabby` provider block into `cordis.patch.yml`."""
        path = self.patch_file_path(profile)
        path.parent.mkdir(parents=True, exist_ok=True)
        rendered = self.preview_patch(models, profile=profile)
        path.write_text(rendered, encoding="utf-8")
        return path

    def is_web_running(self) -> bool:
        """Return True if the Colabby-managed `dsh web` process is alive."""
        return self._web_proc is not None and self._web_proc.poll() is None

    def _resolve_dsh_command(self) -> tuple[Path | None, str | None, str | None]:
        bin_dir, ver_str, meets = _find_compatible_node_bin_dir()
        search_path = os.environ.get("PATH", "")
        if bin_dir is not None:
            search_path = f"{bin_dir}{os.pathsep}{search_path}"
        dsh_bin = shutil.which("dsh", path=search_path)
        npx_bin = shutil.which("npx", path=search_path)
        if not meets:
            return bin_dir, dsh_bin, npx_bin
        return bin_dir, dsh_bin, npx_bin

    def _public_web_url(self) -> str:
        """Return the browser-reachable dsh web URL, rewriting loopback to COLABBY_DSH_PUBLIC_URL."""
        raw = self._web_auth_url or f"http://127.0.0.1:{self.settings.colabby_dsh_web_port}"
        public_base = self.settings.colabby_dsh_public_url.strip().rstrip("/")
        if not public_base:
            return raw
        pub = urlsplit(public_base)
        cur = urlsplit(raw)
        path = cur.path or pub.path or "/"
        return urlunsplit((pub.scheme, pub.netloc, path, cur.query, cur.fragment))

    def get_status(self, models: list[ModelRecord], profile: str | None = None) -> dict[str, Any]:
        """Return Node version, dsh availability, patch path, preview, and web UI state."""
        bin_dir, node_ver, meets_floor = _find_compatible_node_bin_dir()
        node_ok = bin_dir is not None
        _, dsh_bin, npx_bin = self._resolve_dsh_command()
        patch_path = self.patch_file_path(profile)
        return {
            "node_installed": node_ok,
            "node_version": node_ver,
            "node_meets_dsh_floor": meets_floor,
            "min_node_version": "24.22.2",
            "dsh_installed": dsh_bin is not None,
            "npx_available": npx_bin is not None,
            "dsh_home": str(self.settings.resolved_dsh_home),
            "profile": profile or self.settings.colabby_dsh_profile,
            "patch_path": str(patch_path),
            "patch_exists": patch_path.exists(),
            "patch_preview": self.preview_patch(models, profile=profile),
            "web_running": self.is_web_running(),
            "web_url": self._public_web_url(),
        }

    def _drain_web_output(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            if self._web_auth_url is None:
                match = _URL_RE.search(line)
                if match:
                    self._web_auth_url = match.group(0).rstrip(".,);'\"")

    def launch_web(self) -> dict[str, Any]:
        """Launch `dsh web --no-open` locally with COLABBY_API_KEY exported."""
        if self.is_web_running():
            return {
                "running": True,
                "url": self._public_web_url(),
            }

        bin_dir, node_ver, meets_floor = _find_compatible_node_bin_dir()
        if bin_dir is None or not meets_floor:
            raise RuntimeError(
                f"DeepSeek Harness requires Node >= 24.22.2 (detected: {node_ver or 'none'}). "
                "Upgrade Node (e.g. `fnm install 24.22.3 && fnm use 24.22.3`)."
            )

        _, dsh_bin, npx_bin = self._resolve_dsh_command()
        profile = (self.settings.colabby_dsh_profile or "web").strip()
        extra_args: list[str] = []
        public_url = self.settings.colabby_dsh_public_url.strip().rstrip("/")
        if public_url:
            parsed_pub = urlsplit(public_url)
            if parsed_pub.netloc:
                extra_args.extend(["--public-url", public_url, "--trusted-host", parsed_pub.netloc])
        if dsh_bin:
            cmd = [
                dsh_bin,
                "--profile",
                profile,
                "--no-open",
                "--port",
                str(self.settings.colabby_dsh_web_port),
                *extra_args,
            ]
        elif npx_bin:
            cmd = [
                npx_bin,
                "--yes",
                "@deepseek-ai/dsh",
                "--profile",
                profile,
                "--no-open",
                "--port",
                str(self.settings.colabby_dsh_web_port),
                *extra_args,
            ]
        else:
            raise RuntimeError("Neither `dsh` nor `npx` was found in PATH.")

        env = os.environ.copy()
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
        env["COLABBY_API_KEY"] = self.settings.colabby_api_key
        env["DSH_HOME"] = str(self.settings.resolved_dsh_home)
        self._web_auth_url = None
        # Run from $HOME so dsh never tries to parse Colabby's own .env file.
        self._web_proc = subprocess.Popen(
            cmd,
            cwd=str(Path.home()),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        threading.Thread(target=self._drain_web_output, args=(self._web_proc,), daemon=True).start()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and self._web_auth_url is None:
            if self._web_proc.poll() is not None:
                break
            time.sleep(0.1)

        return {
            "running": self.is_web_running(),
            "pid": self._web_proc.pid,
            "url": self._public_web_url(),
        }

    def stop_web(self) -> dict[str, Any]:
        """Terminate the Colabby-managed `dsh web` subprocess if running."""
        if self._web_proc is not None and self._web_proc.poll() is None:
            self._web_proc.terminate()
            try:
                self._web_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._web_proc.kill()
        self._web_proc = None
        self._web_auth_url = None
        return {"running": False}

    def client_snippets(self, active_model: str | None) -> dict[str, str]:
        """Return ready-to-copy client snippets pointing to Colabby's gateway."""
        model = active_model or "glm-5.3-flash-2.51bpw"
        base_v1 = self.settings.public_gateway_base_url
        base_anthropic = self.settings.public_anthropic_base_url
        api_key = self.settings.colabby_api_key
        return {
            "dsh": (
                f'export COLABBY_API_KEY="{api_key}"\n'
                f'export DSH_HOME="{self.settings.resolved_dsh_home}"\n'
                f"cd ~ && dsh web"
            ),
            "openai_env": (
                f'export OPENAI_BASE_URL="{base_v1}"\n'
                f'export OPENAI_API_KEY="{api_key}"\n'
                f'export OPENAI_MODEL="{model}"'
            ),
            "claude_code": (
                f'ANTHROPIC_BASE_URL="{base_anthropic}" \\\n'
                f'ANTHROPIC_AUTH_TOKEN="{api_key}" \\\n'
                f'ANTHROPIC_MODEL="{model}" \\\n'
                f"claude"
            ),
            "curl": (
                f"curl -s {base_v1}/chat/completions \\\n"
                f'  -H "Content-Type: application/json" \\\n'
                f'  -H "Authorization: Bearer {api_key}" \\\n'
                f'  -d \'{{"model":"{model}","messages":[{{"role":"user","content":"Hello!"}}]}}\''
            ),
        }
