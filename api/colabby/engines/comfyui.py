"""ComfyUI engine runner for Flux, LTX-Video, Wan 2.1, and custom image/video workflows."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import shlex
from typing import Any

from ..schemas import EngineType, ModelRecord
from .base import EngineRunner
from .download_helper import (
    build_aria2_hf_download_block,
    build_hf_download_block,
    build_hf_env_setup,
)
from .metrics_helper import build_metrics_sidecar_block


class ComfyUiRunner(EngineRunner):
    """Serves ComfyUI API headless on Colab T4/L4/A100/G4 via SSH-tunneled port 8188."""

    engine_type = EngineType.COMFYUI
    health_path = "/system_stats"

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
        """Build remote bash script to setup ComfyUI, restore/download weights, and serve."""
        del context_length
        hf_env_sh = build_hf_env_setup(hf_token)
        slug_q = shlex.quote(model.slug)
        model_dir = f"/content/models/{model.slug}"
        model_dir_q = shlex.quote(model_dir)

        drive_restore = ""
        if use_drive_cache:
            drive_restore = f"""
if colabby_drive_exists "models/{model.slug}"; then
  echo "[comfyui] Restoring {model.slug} weights from Google Drive Vault..."
  colabby_drive_pull "models/{model.slug}" {model_dir_q}
fi
"""

        weights_raw = model.engine_config.get("weights") or []
        weights: list[dict[str, Any]] = [w for w in weights_raw if isinstance(w, dict)]

        download_blocks: list[str] = []
        symlink_lines: list[str] = []

        if weights:
            grouped: dict[str, list[str]] = defaultdict(list)
            for item in weights:
                repo = str(item.get("hf_repo") or model.hf_repo)
                filename = str(item.get("filename") or "")
                subfolder = str(item.get("subfolder") or "checkpoints")
                if not filename:
                    continue
                grouped[repo].append(filename)
                base_name = Path(filename).name
                base_q = shlex.quote(base_name)
                sub_dir = f"/content/ComfyUI/models/{subfolder}"
                sub_dir_q = shlex.quote(sub_dir)
                symlink_lines.append(
                    f"mkdir -p {sub_dir_q}\n"
                    f'FOUND_WEIGHT="$(find {model_dir_q} -type f -name {base_q} 2>/dev/null | head -n1)"\n'
                    f'if [ -n "$FOUND_WEIGHT" ]; then ln -sf "$FOUND_WEIGHT" {sub_dir_q}/{base_q}; fi'
                )

            for repo, filenames in grouped.items():
                checks = " || ".join(
                    f'[ -z "$(find {model_dir_q} -type f -name {shlex.quote(Path(fn).name)} 2>/dev/null | head -n1)" ]'
                    for fn in filenames
                )
                dl = build_aria2_hf_download_block(repo, model_dir, filenames)
                download_blocks.append(
                    f"""if {checks}; then
  echo "[comfyui] Downloading weights from {repo}..."
{dl}
  DID_DOWNLOAD=1
fi"""
                )
        else:
            dl = build_hf_download_block(model.hf_repo, model_dir)
            download_blocks.append(
                f"""if [ -z "$(find {model_dir_q} -type f \\( -name '*.safetensors' -o -name '*.ckpt' \\) 2>/dev/null | head -n1)" ]; then
  echo "[comfyui] Downloading {model.hf_repo}..."
{dl}
  DID_DOWNLOAD=1
fi"""
            )
            symlink_lines.append(
                f"mkdir -p /content/ComfyUI/models/checkpoints\n"
                f'find {model_dir_q} -type f \\( -name "*.safetensors" -o -name "*.ckpt" \\) | while read -r wf; do\n'
                f'  ln -sf "$wf" "/content/ComfyUI/models/checkpoints/$(basename "$wf")"\n'
                f"done"
            )

        download_section = "\n".join(download_blocks)
        symlink_section = "\n".join(symlink_lines)
        drive_push_section = ""
        if use_drive_cache and save_to_drive:
            drive_push_section = f"""
if [ "$DID_DOWNLOAD" = "1" ]; then
  echo "[comfyui] Saving {model.slug} weights to Google Drive Vault..."
  if ! colabby_drive_push {model_dir_q} "models/{model.slug}"; then
    echo "[comfyui] Warning: Google Drive Vault upload failed; continuing with local weights." >&2
  fi
fi
"""

        return f"""#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

{hf_env_sh}
{drive_helpers_sh if use_drive_cache else ""}

nvidia-smi || true
if ! python3 -c "import huggingface_hub" 2>/dev/null; then
  pip -q install -U huggingface_hub hf_transfer
fi

if [ ! -d /content/ComfyUI ]; then
  echo "[comfyui] Cloning ComfyUI..."
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /content/ComfyUI
fi

if ! python3 -c "import torch, safetensors, einops, kornia" 2>/dev/null; then
  echo "[comfyui] Installing ComfyUI Python dependencies..."
  pip -q install -r /content/ComfyUI/requirements.txt
fi

mkdir -p {model_dir_q}
for d in /content/models/*; do
  [ -d "$d" ] && [ "$(basename "$d")" != {slug_q} ] && rm -rf "$d"
done

{drive_restore}

DID_DOWNLOAD=0
{download_section}
{drive_push_section}

echo "[comfyui] Linking weights into /content/ComfyUI/models..."
{symlink_section}

{build_metrics_sidecar_block()}

echo "[comfyui] Launching headless ComfyUI on 127.0.0.1:{remote_port}..."
cd /content/ComfyUI
nohup python3 /content/ComfyUI/main.py \\
  --listen 127.0.0.1 \\
  --port {remote_port} \\
  --disable-auto-launch > /tmp/comfyui.log 2>&1 < /dev/null &
SRV_PID=$!

for i in $(seq 1 120); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "[comfyui] Server process died unexpectedly! Last logs:"
    tail -n 60 /tmp/comfyui.log || true
    exit 1
  fi
  if curl -fsS http://127.0.0.1:{remote_port}/system_stats >/dev/null 2>&1; then
    echo "[comfyui] Ready on 127.0.0.1:{remote_port}"
    exit 0
  fi
  if [ $((i % 10)) -eq 0 ]; then
    echo "[comfyui] Still initializing ComfyUI ($((i * 2))s)..."
  fi
  sleep 2
done

echo "[comfyui] Timed out waiting for /system_stats"
tail -n 60 /tmp/comfyui.log || true
exit 1
""".strip()
