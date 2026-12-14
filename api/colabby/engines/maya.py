"""Project Maya (EXL3 + DFlash2) engine runner for Colab G4 Blackwell 96GB."""

from __future__ import annotations

import json
import shlex

from ..schemas import EngineType, ModelRecord
from .base import EngineRunner
from .download_helper import build_hf_download_block, build_hf_env_setup
from .metrics_helper import build_metrics_sidecar_block


class MayaRunner(EngineRunner):
    """Runs EXL3 models with Project Maya tuned for RTX PRO 6000 Blackwell (sm_120)."""

    engine_type = EngineType.MAYA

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
        """Build remote bash script following colab-g4-glm53 tuned settings."""
        hf_env_sh = build_hf_env_setup(hf_token)
        slug_q = shlex.quote(model.slug)
        hf_repo_py = json.dumps(model.hf_repo)
        model_dir = f"/content/models/{model.slug}"
        model_dir_q = shlex.quote(model_dir)
        model_dir_py = json.dumps(model_dir)
        spec_min_p = str(model.engine_config.get("spec_min_p", "0.95"))
        drafter_repo = str(
            model.engine_config.get("drafter_repo") or "Anbeeld/GLM-5.3-Flash-DFlash2-GGUF"
        )
        drafter_file = str(
            model.engine_config.get("drafter_file") or "GLM-5.3-Flash-DFlash2-Q4_K_M.gguf"
        )
        drafter_url = f"https://huggingface.co/{drafter_repo}/resolve/main/{drafter_file}"
        drafter_local = f"/content/models/dflash2/{drafter_file}"

        kv_args = (
            ["--kv", "k8v4"]
            if context_length <= 131072
            else ["--kv", "int8", "--kv-resident", "20480"]
        )
        cfg_payload = {
            "exe": "/content/project-maya/build/maya",
            "pack": f"{model_dir}/pack",
            "tokenizer": f"{model_dir}/pack/tokenizer",
            "model": model.slug,
            "model_name": model.slug,
            "host": "127.0.0.1",
            "port": remote_port,
            "max_context": context_length,
            "args": [
                "--glm-pack",
                f"{model_dir}/pack",
                "--max-context",
                str(context_length),
                "--vram-reserve-mib",
                "200",
                "--glm-ram-resident",
                "--dflash",
                drafter_local,
                "--spec-min-p",
                spec_min_p,
                *kv_args,
            ],
            "env": {
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "CUDA_VISIBLE_DEVICES": "0",
                "MAYA_GLM_PCIE_SHARE": "0.00",
                "MAYA_GLM_CPU_LANE": "18",
                "MAYA_GLM_NGRAM_DRAFT": "1",
                "MAYA_GLM_DSA_GRAPHS": "1",
            },
        }
        cfg_json_q = shlex.quote(json.dumps(cfg_payload, indent=2))

        drive_bin_restore = (
            """
if [ ! -x /content/project-maya/build/maya ] && colabby_drive_exists "bins/maya-sm120"; then
  echo "[maya] Restoring prebuilt maya (sm_120) binary from Drive..."
  mkdir -p /content/project-maya/build
  colabby_drive_pull "bins/maya-sm120" /content/project-maya/build
  chmod +x /content/project-maya/build/maya || true
fi
""".strip()
            if use_drive_cache
            else ""
        )

        drive_bin_save = (
            """
if [ -x /content/project-maya/build/maya ] && ! colabby_drive_exists "bins/maya-sm120"; then
  echo "[maya] Caching prebuilt maya binary to Drive..."
  colabby_drive_push /content/project-maya/build "bins/maya-sm120" || true
fi
""".strip()
            if (use_drive_cache or save_to_drive)
            else ""
        )

        drive_model_restore = (
            f"""
if [ ! -f {model_dir_q}/pack/dense.bin ] && colabby_drive_exists "models/{model.slug}"; then
  echo "[maya] Restoring {model.slug} from Google Drive Vault..."
  colabby_drive_pull "models/{model.slug}" {model_dir_q}
fi
if [ ! -f {shlex.quote(drafter_local)} ] && colabby_drive_exists "drafters/{model.slug}"; then
  colabby_drive_pull "drafters/{model.slug}" /content/models/dflash2
fi
""".strip()
            if use_drive_cache
            else ""
        )

        drive_model_save = (
            f"""
if [ -f {model_dir_q}/pack/dense.bin ] && ! colabby_drive_exists "models/{model.slug}"; then
  echo "[maya] Saving packed model {model.slug} to Google Drive Vault..."
  if ! colabby_drive_push {model_dir_q} "models/{model.slug}"; then
    echo "[maya] Warning: Google Drive Vault upload failed; continuing with local weights." >&2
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

echo "[maya] Checking dependencies..."
if ! command -v ninja >/dev/null 2>&1 || ! command -v cmake >/dev/null 2>&1; then
  apt-get -qq update
  apt-get -qq install -y aria2 ninja-build cmake build-essential
fi
if ! python3 -c "import huggingface_hub, jinja2, regex, yaml, tqdm, requests, PIL, psutil, jsonschema" 2>/dev/null; then
  pip -q install -U huggingface_hub jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5"
fi

mkdir -p /content/models/dflash2 {model_dir_q}
# Evict other cached models on ephemeral /content disk so large quants fit
for d in /content/models/*; do
  [ -d "$d" ] && [ "$(basename "$d")" != {slug_q} ] && [ "$(basename "$d")" != "dflash2" ] && rm -rf "$d"
done

if [ ! -d /content/project-maya ]; then
  git clone --depth 1 https://github.com/mw00/project-maya.git /content/project-maya
fi

{drive_bin_restore}

if [ ! -x /content/project-maya/build/maya ]; then
  echo "[maya] Building Project Maya for CUDA sm_120..."
  cd /content/project-maya
  python3 -c 'import setup as S; S.get_llama_cpp()'
  cmake -G Ninja -S . -B build \\
    -DCMAKE_BUILD_TYPE=Release \\
    -DSTRATA_ENABLE_CUDA=ON \\
    -DCMAKE_CUDA_ARCHITECTURES=120 \\
    -DSTRATA_NATIVE_EXPERTS=ON \\
    -DSTRATA_BUILD_TESTS=OFF \\
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \\
    -DCUDAToolkit_ROOT=/usr/local/cuda \\
    -DSTRATA_GGML_DIR=/content/project-maya/third_party/llama.cpp
  CPU_COUNT="$(nproc 2>/dev/null || echo 4)"
  RAM_GIB="$(awk '/MemTotal:/ {{printf "%d", $2/1048576}}' /proc/meminfo 2>/dev/null || echo 32)"
  RAM_JOBS=$(( RAM_GIB / 2 ))
  [ "$RAM_JOBS" -lt 1 ] && RAM_JOBS=1
  BUILD_JOBS="$CPU_COUNT"
  [ "$BUILD_JOBS" -gt "$RAM_JOBS" ] && BUILD_JOBS="$RAM_JOBS"
  [ "$BUILD_JOBS" -gt 24 ] && BUILD_JOBS=24
  cmake --build build --target maya -j "$BUILD_JOBS"
  {drive_bin_save}
fi

{drive_model_restore}

if [ ! -f {shlex.quote(drafter_local)} ]; then
  echo "[maya] Downloading DFlash2 drafter..."
  CURL_AUTH=()
  if [ -n "${{HF_TOKEN:-}}" ]; then CURL_AUTH=(-H "Authorization: Bearer $HF_TOKEN"); fi
  curl -fSL "${{CURL_AUTH[@]}}" -o {shlex.quote(drafter_local)}.tmp {shlex.quote(drafter_url)}
  mv -f {shlex.quote(drafter_local)}.tmp {shlex.quote(drafter_local)}
fi

if [ ! -f {model_dir_q}/pack/dense.bin ]; then
  echo "[maya] Downloading {model.hf_repo} from Hugging Face..."
{build_hf_download_block(model.hf_repo, model_dir)}
  echo "[maya] Packing EXL3 weights..."
  python3 /content/project-maya/tools/exl3_pack.py --model {model_dir_q}
  {drive_model_save}
fi

printf '%s\\n' {cfg_json_q} > /content/maya-config.json

pkill -f "serve/server.py" 2>/dev/null || true
pkill -f "build/maya" 2>/dev/null || true
sleep 1

{build_metrics_sidecar_block()}

echo "[maya] Starting Maya server on 127.0.0.1:{remote_port}..."
nohup python3 /content/project-maya/serve/server.py \\
  --engine maya \\
  --config /content/maya-config.json \\
  --host 127.0.0.1 \\
  --port {remote_port} \\
  > /content/maya-server.log 2>&1 < /dev/null &
SRV_PID=$!

for i in $(seq 1 270); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    tail -n 50 /content/maya-server.log >&2 || true
    echo "[maya] Server exited unexpectedly" >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:{remote_port}/v1/models" >/dev/null 2>&1; then
    echo "[maya] Server ready on 127.0.0.1:{remote_port}"
    exit 0
  fi
  if [ $((i % 10)) -eq 0 ]; then
    echo "[maya] Still loading EXL3 weights into VRAM ($((i * 2))s)..."
  fi
  sleep 2
done

tail -n 50 /content/maya-server.log >&2 || true
echo "[maya] Server timed out waiting for /v1/models" >&2
exit 1
""".strip()
