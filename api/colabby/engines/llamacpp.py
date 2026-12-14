"""llama.cpp (`llama-server`) engine runner for GGUF models."""

from __future__ import annotations

import json
import shlex

from ..schemas import EngineType, ModelRecord
from .base import EngineRunner
from .download_helper import build_hf_download_block, build_hf_env_setup
from .metrics_helper import build_metrics_sidecar_block


class LlamaCppRunner(EngineRunner):
    """Serves GGUF models on Colab T4/L4/A100/G4 via llama-server."""

    engine_type = EngineType.LLAMACPP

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
        """Build remote bash script to restore/build llama-server and serve GGUF weights."""
        hf_env_sh = build_hf_env_setup(hf_token)
        slug_q = shlex.quote(model.slug)
        hf_repo_py = json.dumps(model.hf_repo)
        gguf_pattern = str(model.engine_config.get("gguf_pattern") or "*.gguf")
        gguf_pattern_py = json.dumps(gguf_pattern)
        model_dir = f"/content/models/{model.slug}"
        model_dir_q = shlex.quote(model_dir)
        model_dir_py = json.dumps(model_dir)

        drive_bin_restore = (
            """
if [ ! -x /content/llama.cpp/build/bin/llama-server ]; then
  if colabby_drive_exists "$BIN_CACHE_KEY"; then
    echo "[llamacpp] Restoring prebuilt llama-server ($BIN_CACHE_KEY) from Drive..."
    mkdir -p /content/llama.cpp/build/bin
    colabby_drive_pull "$BIN_CACHE_KEY" /content/llama.cpp/build/bin
    chmod +x /content/llama.cpp/build/bin/llama-server || true
    ldconfig -n /content/llama.cpp/build/bin || true
    for f in /content/llama.cpp/build/bin/lib*.so.1; do
      [ -e "$f" ] && ln -sf "$(basename "$f")" "${f%.1}"
    done
    if ! LD_LIBRARY_PATH="/content/llama.cpp/build/bin:${LD_LIBRARY_PATH:-}" /content/llama.cpp/build/bin/llama-server --version >/dev/null 2>&1; then
      echo "[llamacpp] Restored binary failed self-check; will rebuild."
      rm -f /content/llama.cpp/build/bin/llama-server
    fi
  fi
fi
""".strip()
            if use_drive_cache
            else ""
        )

        drive_bin_save_prebuilt = (
            """          echo "[llamacpp] Prebuilt $PRE_TAG verified! Caching to Drive ($BIN_CACHE_KEY)..."
          mkdir -p /tmp/llama-prebuilt/upload
          for f in /content/llama.cpp/build/bin/*; do
            [ -f "$f" ] && [ ! -L "$f" ] && cp "$f" /tmp/llama-prebuilt/upload/
          done
          colabby_drive_push /tmp/llama-prebuilt/upload "$BIN_CACHE_KEY" || true"""
            if (use_drive_cache or save_to_drive)
            else '          echo "[llamacpp] Prebuilt $PRE_TAG verified!"'
        )

        drive_bin_save_source = (
            '  colabby_drive_push /content/llama.cpp/build/bin "$BIN_CACHE_KEY" || true'
            if (use_drive_cache or save_to_drive)
            else ""
        )

        drive_model_restore = (
            f"""
if [ -z "$(find {model_dir_q} -name '*.gguf' 2>/dev/null | head -n1)" ] && colabby_drive_exists "models/{model.slug}"; then
  echo "[llamacpp] Restoring {model.slug} from Google Drive Vault..."
  colabby_drive_pull "models/{model.slug}" {model_dir_q}
fi
""".strip()
            if use_drive_cache
            else ""
        )

        drive_model_save = (
            f"""
if ! colabby_drive_exists "models/{model.slug}"; then
  echo "[llamacpp] Saving {model.slug} to Google Drive Vault..."
  if ! colabby_drive_push {model_dir_q} "models/{model.slug}"; then
    echo "[llamacpp] Warning: Google Drive Vault upload failed; continuing with local weights." >&2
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
GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ' || echo 80)"
VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ' || echo 16000)"
[ -z "$GPU_CC" ] && GPU_CC="80"
[ -z "$VRAM_MIB" ] && VRAM_MIB="16000"
BIN_CACHE_KEY="bins/llamacpp-sm$GPU_CC"
echo "COLABBY_GPU=$GPU_NAME"

{hf_env_sh}
{drive_helpers_sh if (use_drive_cache or save_to_drive) else ""}

if ! python3 -c "import huggingface_hub" 2>/dev/null; then
  pip -q install -U huggingface_hub hf_transfer
fi

mkdir -p {model_dir_q}
for d in /content/models/*; do
  [ -d "$d" ] && [ "$(basename "$d")" != {slug_q} ] && rm -rf "$d"
done

{drive_bin_restore}

if [ ! -x /content/llama.cpp/build/bin/llama-server ]; then
  echo "[llamacpp] Checking official prebuilt llama.cpp CUDA release..."
  PREBUILT_URLS="$(python3 - <<'PY' 2>/dev/null || true
import json, urllib.request
req = urllib.request.Request(
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
    headers={{"User-Agent": "Colabby/0.1"}},
)
with urllib.request.urlopen(req, timeout=20) as resp:
    releases = json.loads(resp.read().decode("utf-8"))
for rel in releases:
    assets = {{a.get("name", ""): a.get("browser_download_url", "") for a in rel.get("assets", [])}}
    llama_url = ""
    cudart_url = ""
    for name, url in assets.items():
        low = name.lower()
        if low.startswith("llama-") and low.endswith("-bin-ubuntu-cuda-12.8-x64.tar.gz"):
            llama_url = url
        elif low.startswith("cudart-llama-") and low.endswith("-bin-ubuntu-cuda-12.8-x64.tar.gz"):
            cudart_url = url
    if llama_url and cudart_url:
        print(f"{{rel.get('tag_name', 'latest')}}|{{llama_url}}|{{cudart_url}}")
        break
PY
)"
  if [ -n "$PREBUILT_URLS" ]; then
    PRE_TAG="$(printf '%s' "$PREBUILT_URLS" | cut -d'|' -f1)"
    PRE_LLAMA="$(printf '%s' "$PREBUILT_URLS" | cut -d'|' -f2)"
    PRE_CUDART="$(printf '%s' "$PREBUILT_URLS" | cut -d'|' -f3)"
    echo "[llamacpp] Downloading prebuilt llama.cpp ($PRE_TAG, ubuntu-cuda-12.8-x64)..."
    rm -rf /tmp/llama-prebuilt && mkdir -p /tmp/llama-prebuilt/extracted /content/llama.cpp/build/bin
    if curl -fsSL "$PRE_LLAMA" -o /tmp/llama-prebuilt/llama.tar.gz && curl -fsSL "$PRE_CUDART" -o /tmp/llama-prebuilt/cudart.tar.gz; then
      tar -xzf /tmp/llama-prebuilt/llama.tar.gz -C /tmp/llama-prebuilt/extracted
      tar -xzf /tmp/llama-prebuilt/cudart.tar.gz -C /tmp/llama-prebuilt/extracted
      rm -f /tmp/llama-prebuilt/llama.tar.gz /tmp/llama-prebuilt/cudart.tar.gz
      PRE_SRV="$(find /tmp/llama-prebuilt/extracted -name 'llama-server' -type f | head -n1)"
      if [ -n "$PRE_SRV" ]; then
        PRE_DIR="$(dirname "$PRE_SRV")"
        cp -L "$PRE_SRV" /content/llama.cpp/build/bin/
        for so in "$PRE_DIR"/libllama.so* "$PRE_DIR"/libllama-common.so* "$PRE_DIR"/libllama-server-impl.so* "$PRE_DIR"/libggml*.so* "$PRE_DIR"/libmtmd*.so*; do
          [ -f "$so" ] && [ ! -L "$so" ] && cp -L "$so" /content/llama.cpp/build/bin/
        done
        for cso in /tmp/llama-prebuilt/extracted/cudart-*/lib*.so*; do
          [ -f "$cso" ] && cp -L "$cso" /content/llama.cpp/build/bin/
        done
        chmod +x /content/llama.cpp/build/bin/llama-server || true
        ldconfig -n /content/llama.cpp/build/bin || true
        for f in /content/llama.cpp/build/bin/lib*.so.1; do
          [ -e "$f" ] && ln -sf "$(basename "$f")" "${{f%.1}}"
        done
        if LD_LIBRARY_PATH="/content/llama.cpp/build/bin:${{LD_LIBRARY_PATH:-}}" /content/llama.cpp/build/bin/llama-server --version >/dev/null 2>&1; then
{drive_bin_save_prebuilt}
        else
          echo "[llamacpp] Prebuilt binary failed self-check; falling back to source build."
          rm -rf /content/llama.cpp/build/bin
        fi
      fi
    else
      echo "[llamacpp] Prebuilt download failed; falling back to source build."
    fi
    rm -rf /tmp/llama-prebuilt
  fi
fi

if [ ! -x /content/llama.cpp/build/bin/llama-server ]; then
  if ! command -v cmake >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1; then
    apt-get -qq update
    apt-get -qq install -y cmake ninja-build build-essential libcurl4-openssl-dev
  fi
  CPU_COUNT="$(nproc 2>/dev/null || echo 2)"
  RAM_GIB="$(awk '/MemTotal:/ {{printf "%d", $2/1048576}}' /proc/meminfo 2>/dev/null || echo 12)"
  RAM_JOBS=$(( RAM_GIB / 2 ))
  [ "$RAM_JOBS" -lt 1 ] && RAM_JOBS=1
  BUILD_JOBS="$CPU_COUNT"
  [ "$BUILD_JOBS" -gt "$RAM_JOBS" ] && BUILD_JOBS="$RAM_JOBS"
  [ "$BUILD_JOBS" -gt 16 ] && BUILD_JOBS=16
  echo "[llamacpp] Building llama.cpp with CUDA (sm_$GPU_CC, -j $BUILD_JOBS on ${{CPU_COUNT}} vCPU / ${{RAM_GIB}} GiB RAM)..."
  rm -rf /content/llama.cpp
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama.cpp
  cmake -G Ninja -S /content/llama.cpp -B /content/llama.cpp/build \\
    -DCMAKE_BUILD_TYPE=Release \\
    -DGGML_CUDA=ON \\
    -DGGML_NATIVE=OFF \\
    -DCMAKE_CUDA_ARCHITECTURES="$GPU_CC" \\
    -DLLAMA_BUILD_SERVER=ON \\
    -DLLAMA_BUILD_TESTS=OFF
  cmake --build /content/llama.cpp/build --target llama-server -j "$BUILD_JOBS"
{drive_bin_save_source}
fi

{drive_model_restore}

if [ -z "$(find {model_dir_q} -name '*.gguf' 2>/dev/null | head -n1)" ]; then
  echo "[llamacpp] Downloading {model.hf_repo} ({gguf_pattern})..."
{build_hf_download_block(model.hf_repo, f"/content/models/{model.slug}", [gguf_pattern])}
  {drive_model_save}
fi

GGUF_FILE="$(find {model_dir_q} -name '*.gguf' | sort | head -n1)"
if [ -z "$GGUF_FILE" ]; then
  echo "[llamacpp] No GGUF file found in {model_dir}" >&2
  exit 1
fi

pkill -f "llama-server" 2>/dev/null || true
sleep 1

{build_metrics_sidecar_block()}

export LD_LIBRARY_PATH="/content/llama.cpp/build/bin:${{LD_LIBRARY_PATH:-}}"
MIN_VRAM_MIB={int(model.min_vram_gb) * 900}
if [ "${{GPU_CC:-80}}" -ge 80 ] 2>/dev/null && [ "${{VRAM_MIB:-16000}}" -ge "$MIN_VRAM_MIB" ] 2>/dev/null; then
  KV_ARGS=(--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0)
else
  echo "[llamacpp] Using compatible KV/Flash-Attn mode (GPU sm_$GPU_CC, VRAM ${{VRAM_MIB}} MiB)..."
  KV_ARGS=(--flash-attn auto)
fi
echo "[llamacpp] Starting llama-server on 127.0.0.1:{remote_port}..."
nohup /content/llama.cpp/build/bin/llama-server \\
  --host 127.0.0.1 \\
  --port {remote_port} \\
  -m "$GGUF_FILE" \\
  --ctx-size {context_length} \\
  "${{KV_ARGS[@]}}" \\
  --alias {slug_q} \\
  > /content/llamacpp-server.log 2>&1 < /dev/null &
SRV_PID=$!

for i in $(seq 1 180); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    tail -n 50 /content/llamacpp-server.log >&2 || true
    echo "[llamacpp] Server exited unexpectedly" >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:{remote_port}/v1/models" >/dev/null 2>&1; then
    echo "[llamacpp] Server ready on 127.0.0.1:{remote_port}"
    exit 0
  fi
  if [ $((i % 10)) -eq 0 ]; then
    echo "[llamacpp] Still loading weights into VRAM ($((i * 2))s)..."
  fi
  sleep 2
done

tail -n 50 /content/llamacpp-server.log >&2 || true
echo "[llamacpp] Server timed out waiting for /v1/models" >&2
exit 1
""".strip()
