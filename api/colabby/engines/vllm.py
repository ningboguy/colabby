"""vLLM engine runner for FP8 / AWQ / BF16 models on Colab."""

from __future__ import annotations

import json
import shlex

from ..schemas import EngineType, ModelRecord
from .base import EngineRunner
from .download_helper import build_hf_download_block, build_hf_env_setup
from .metrics_helper import build_metrics_sidecar_block


class VllmRunner(EngineRunner):
    """Serves Hugging Face weights via `vllm serve` on Colab L4/A100/G4."""

    engine_type = EngineType.VLLM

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
        """Build remote bash script to prepare weights and start `vllm serve`."""
        hf_env_sh = build_hf_env_setup(hf_token)
        slug_q = shlex.quote(model.slug)
        hf_repo_py = json.dumps(model.hf_repo)
        model_dir = f"/content/models/{model.slug}"
        model_dir_q = shlex.quote(model_dir)
        model_dir_py = json.dumps(model_dir)
        quant = str(model.engine_config.get("quantization") or "")
        quant_flag = f"--quantization {shlex.quote(quant)} " if quant else ""
        enable_prefix_caching = model.engine_config.get("enable_prefix_caching", True) is not False
        prefix_cache_flag = "--enable-prefix-caching " if enable_prefix_caching else ""

        drive_restore = (
            f"""
if [ ! -f {model_dir_q}/config.json ] && colabby_drive_exists "models/{model.slug}"; then
  echo "[vllm] Restoring {model.slug} from Google Drive Vault..."
  colabby_drive_pull "models/{model.slug}" {model_dir_q}
fi
""".strip()
            if use_drive_cache
            else ""
        )

        drive_save = (
            f"""
if ! colabby_drive_exists "models/{model.slug}"; then
  echo "[vllm] Saving {model.slug} to Google Drive Vault..."
  if ! colabby_drive_push {model_dir_q} "models/{model.slug}"; then
    echo "[vllm] Warning: Google Drive Vault upload failed; continuing with local weights." >&2
  fi
fi
""".strip()
            if save_to_drive
            else ""
        )

        return f"""#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 || echo unknown)"
echo "COLABBY_GPU=$GPU_NAME"

{hf_env_sh}
{drive_helpers_sh}

if ! python3 -c "import vllm" 2>/dev/null; then
  echo "[vllm] Installing vllm & huggingface_hub..."
  pip -q install -U vllm huggingface_hub hf_transfer
fi

mkdir -p {model_dir_q}
for d in /content/models/*; do
  [ -d "$d" ] && [ "$(basename "$d")" != {slug_q} ] && rm -rf "$d"
done

{drive_restore}

if [ ! -f {model_dir_q}/config.json ]; then
  echo "[vllm] Downloading {model.hf_repo}..."
{build_hf_download_block(model.hf_repo, model_dir)}
  {drive_save}
fi

pkill -f "vllm serve" 2>/dev/null || true
sleep 1

{build_metrics_sidecar_block()}

echo "[vllm] Starting vllm serve on 127.0.0.1:{remote_port}..."
nohup vllm serve {model_dir_py} \\
  --host 127.0.0.1 \\
  --port {remote_port} \\
  --served-model-name {slug_q} \\
  --max-model-len {context_length} \\
  {prefix_cache_flag}{quant_flag}> /content/vllm-server.log 2>&1 < /dev/null &
SRV_PID=$!

for i in $(seq 1 210); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    tail -n 50 /content/vllm-server.log >&2 || true
    echo "[vllm] Server exited unexpectedly" >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:{remote_port}/v1/models" >/dev/null 2>&1; then
    echo "[vllm] Server ready on 127.0.0.1:{remote_port}"
    exit 0
  fi
  if [ $((i % 10)) -eq 0 ]; then
    echo "[vllm] Still loading model and warming CUDA graphs ($((i * 2))s)..."
  fi
  sleep 2
done

tail -n 50 /content/vllm-server.log >&2 || true
echo "[vllm] Server timed out waiting for /v1/models" >&2
exit 1
""".strip()
