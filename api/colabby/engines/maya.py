"""Project Maya engine runner (EXL3 + DFlash2 on G4, and maya-ik2 GGUF + DSpark on L4/A100/G4)."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
from typing import Any
from urllib.parse import quote

from ..schemas import EngineType, ModelRecord
from .base import EngineRunner
from .download_helper import (
    build_aria2_hf_download_block,
    build_hf_download_block,
    build_hf_env_setup,
)
from .metrics_helper import build_metrics_sidecar_block


class MayaRunner(EngineRunner):
    """Runs Project Maya models: GLM-5.3 EXL3 (sm_120 G4) and Inkling 2 Mini `maya-ik2` (sm_80+)."""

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
        """Build remote bash script for either GLM EXL3 or `maya-ik2` (Inkling 2 Mini)."""
        variant = str(model.engine_config.get("maya_variant") or "glm").strip().lower()
        if variant == "ik2":
            return self._build_ik2_launch_script(
                model=model,
                context_length=context_length,
                remote_port=remote_port,
                use_drive_cache=use_drive_cache,
                save_to_drive=save_to_drive,
                drive_helpers_sh=drive_helpers_sh,
                hf_token=hf_token,
            )
        return self._build_glm_launch_script(
            model=model,
            context_length=context_length,
            remote_port=remote_port,
            use_drive_cache=use_drive_cache,
            save_to_drive=save_to_drive,
            drive_helpers_sh=drive_helpers_sh,
            hf_token=hf_token,
        )

    def _build_glm_launch_script(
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
        model_dir = f"/content/models/{model.slug}"
        model_dir_q = shlex.quote(model_dir)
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
        env_map: dict[str, str] = {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": "0",
            "MAYA_GLM_PCIE_SHARE": "0.00",
            "MAYA_GLM_CPU_LANE": "18",
            "MAYA_GLM_NGRAM_DRAFT": "1",
            "MAYA_GLM_DSA_GRAPHS": "1",
        }
        extra_env = model.engine_config.get("env")
        if isinstance(extra_env, dict):
            for k, v in extra_env.items():
                env_map[str(k)] = str(v)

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
            "env": env_map,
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

    def _build_ik2_launch_script(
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
        """Build remote bash script for `maya-ik2` (Inkling 2 Mini) on sm_80+ (L4/A100/G4)."""
        hf_env_sh = build_hf_env_setup(hf_token)
        slug_q = shlex.quote(model.slug)
        model_dir = f"/content/models/{model.slug}"
        model_dir_q = shlex.quote(model_dir)

        maya_repo = str(
            model.engine_config.get("maya_repo")
            or "https://github.com/alesha-pro/maya-inkling-mini.git"
        )
        maya_dir = "/content/maya-inkling-mini"
        maya_bin = f"{maya_dir}/build/maya-ik2"

        gguf_file = str(
            model.engine_config.get("gguf_file") or "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
        )
        gguf_basename = Path(gguf_file).name
        gguf_local = f"{model_dir}/{gguf_basename}"

        drafter_repo = str(model.engine_config.get("drafter_repo") or "").strip()
        drafter_file = str(model.engine_config.get("drafter_file") or "").strip()
        drafter_local = f"{model_dir}/{Path(drafter_file).name}" if drafter_file else ""
        drafter_url = (
            f"https://huggingface.co/{drafter_repo}/resolve/main/{quote(drafter_file.lstrip('/'), safe='/')}"
            if drafter_repo and drafter_file
            else ""
        )

        ablate_repo = str(
            model.engine_config.get("ablate_repo") or model.hf_repo
        ).strip()
        ablate_file = str(model.engine_config.get("ablate_file") or "").strip()
        ablate_default = str(model.engine_config.get("ablate_default") or "on").strip().lower()
        ablate_local = f"{model_dir}/{Path(ablate_file).name}" if ablate_file else ""
        ablate_url = (
            f"https://huggingface.co/{ablate_repo}/resolve/main/{quote(ablate_file.lstrip('/'), safe='/')}"
            if ablate_repo and ablate_file
            else ""
        )

        kv_type = str(model.engine_config.get("kv_type") or "fp8")
        draft_ctx = str(model.engine_config.get("draft_ctx") or 65536)
        parallel = int(model.engine_config.get("parallel") or 1)
        session_cache_gb = model.engine_config.get("session_cache_gb", 8)

        ik2_args: list[str] = [
            "--model",
            gguf_local,
            "--max-context",
            str(context_length),
        ]
        if ablate_local:
            ik2_args.extend(["--ablate", ablate_local, "--ablate-default", ablate_default])
        if drafter_local:
            ik2_args.extend(["--draft", drafter_local])
        if parallel > 1:
            ik2_args.extend(["--parallel", str(parallel)])

        env_map: dict[str, str] = {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": "0",
            "IK2_KV": kv_type,
        }
        if drafter_local:
            env_map["IK2_DRAFT_CTX"] = draft_ctx
        # Host-RAM conversation caching applies to single-slot mode (--parallel 1).
        if parallel <= 1 and session_cache_gb and int(session_cache_gb) > 0:
            env_map["IK2_SESSION_CACHE_GB"] = str(int(session_cache_gb))
        extra_env = model.engine_config.get("env")
        if isinstance(extra_env, dict):
            for k, v in extra_env.items():
                env_map[str(k)] = str(v)

        cfg_payload: dict[str, Any] = {
            "exe": maya_bin,
            "tokenizer": f"{model_dir}/ik2/tokenizer",
            "model": model.slug,
            "model_name": model.slug,
            "host": "127.0.0.1",
            "port": remote_port,
            "max_context": context_length,
            "args": ik2_args,
            "env": env_map,
        }
        if ablate_local:
            cfg_payload["ablate"] = {
                "file": ablate_local,
                "default": ablate_default == "on",
            }
        cfg_json_q = shlex.quote(json.dumps(cfg_payload, indent=2))

        drive_bin_restore = (
            f"""
if [ ! -x {shlex.quote(maya_bin)} ] && colabby_drive_exists "$BIN_CACHE_KEY"; then
  echo "[maya-ik2] Restoring prebuilt maya-ik2 ($BIN_CACHE_KEY) from Drive..."
  mkdir -p {shlex.quote(f'{maya_dir}/build')}
  colabby_drive_pull "$BIN_CACHE_KEY" {shlex.quote(f'{maya_dir}/build')}
  chmod +x {shlex.quote(maya_bin)} || true
fi
""".strip()
            if use_drive_cache
            else ""
        )

        drive_bin_save = (
            f"""
if [ -x {shlex.quote(maya_bin)} ] && ! colabby_drive_exists "$BIN_CACHE_KEY"; then
  echo "[maya-ik2] Caching prebuilt maya-ik2 binary to Drive ($BIN_CACHE_KEY)..."
  mkdir -p /tmp/maya-ik2-bin-upload
  cp {shlex.quote(maya_bin)} /tmp/maya-ik2-bin-upload/maya-ik2
  colabby_drive_push /tmp/maya-ik2-bin-upload "$BIN_CACHE_KEY" || true
  rm -rf /tmp/maya-ik2-bin-upload
fi
""".strip()
            if (use_drive_cache or save_to_drive)
            else ""
        )

        drive_model_restore = (
            f"""
if [ ! -f {shlex.quote(gguf_local)} ] && colabby_drive_exists "models/{model.slug}"; then
  echo "[maya-ik2] Restoring {model.slug} from Google Drive Vault..."
  colabby_drive_pull "models/{model.slug}" {model_dir_q}
fi
""".strip()
            if use_drive_cache
            else ""
        )

        drive_model_save = (
            f"""
if [ -f {shlex.quote(gguf_local)} ] && ! colabby_drive_exists "models/{model.slug}"; then
  echo "[maya-ik2] Saving {model.slug} to Google Drive Vault..."
  if ! colabby_drive_push {model_dir_q} "models/{model.slug}"; then
    echo "[maya-ik2] Warning: Google Drive Vault upload failed; continuing with local weights." >&2
  fi
fi
""".strip()
            if save_to_drive
            else ""
        )

        drafter_download_block = (
            f"""
if [ ! -f {shlex.quote(drafter_local)} ]; then
  echo "[maya-ik2] Downloading DSpark drafter ({Path(drafter_file).name})..."
  CURL_AUTH=()
  if [ -n "${{HF_TOKEN:-}}" ]; then CURL_AUTH=(-H "Authorization: Bearer $HF_TOKEN"); fi
  curl -fSL "${{CURL_AUTH[@]}}" -o {shlex.quote(drafter_local)}.tmp {shlex.quote(drafter_url)}
  mv -f {shlex.quote(drafter_local)}.tmp {shlex.quote(drafter_local)}
fi
""".strip()
            if drafter_url
            else ""
        )

        ablate_download_block = (
            f"""
if [ ! -f {shlex.quote(ablate_local)} ]; then
  echo "[maya-ik2] Downloading refusal-direction vector ({Path(ablate_file).name})..."
  CURL_AUTH=()
  if [ -n "${{HF_TOKEN:-}}" ]; then CURL_AUTH=(-H "Authorization: Bearer $HF_TOKEN"); fi
  curl -fSL "${{CURL_AUTH[@]}}" -o {shlex.quote(ablate_local)}.tmp {shlex.quote(ablate_url)}
  mv -f {shlex.quote(ablate_local)}.tmp {shlex.quote(ablate_local)}
fi
""".strip()
            if ablate_url
            else ""
        )

        gguf_dl_block = build_aria2_hf_download_block(model.hf_repo, model_dir, [gguf_file])

        return f"""#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 || echo unknown)"
GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ' || echo 89)"
[ -z "$GPU_CC" ] && GPU_CC="89"
BIN_CACHE_KEY="bins/maya-ik2-sm$GPU_CC"
echo "COLABBY_GPU=$GPU_NAME"

if [ "$GPU_CC" -lt 80 ] 2>/dev/null; then
  echo "[maya-ik2] Requires CUDA compute capability sm_80+ (L4, A100, or G4); detected sm_$GPU_CC ($GPU_NAME)." >&2
  exit 1
fi

{hf_env_sh}
{drive_helpers_sh if (use_drive_cache or save_to_drive) else ""}

echo "[maya-ik2] Checking dependencies..."
if ! command -v ninja >/dev/null 2>&1 || ! command -v cmake >/dev/null 2>&1; then
  apt-get -qq update
  apt-get -qq install -y aria2 ninja-build cmake build-essential
fi
if ! python3 -c "import numpy, huggingface_hub, jinja2, regex, yaml, tqdm, requests, PIL, psutil, jsonschema" 2>/dev/null; then
  pip -q install -U numpy huggingface_hub jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5"
fi

mkdir -p {model_dir_q}
for d in /content/models/*; do
  [ -d "$d" ] && [ "$(basename "$d")" != {slug_q} ] && rm -rf "$d"
done

if [ ! -f {shlex.quote(f'{maya_dir}/CMakeLists.txt')} ]; then
  rm -rf {shlex.quote(maya_dir)}
  git clone --depth 1 {shlex.quote(maya_repo)} {shlex.quote(maya_dir)}
fi

{drive_bin_restore}

if [ ! -x {shlex.quote(maya_bin)} ]; then
  echo "[maya-ik2] Building maya-ik2 for CUDA sm_$GPU_CC..."
  cd {shlex.quote(maya_dir)}
  cmake -G Ninja -S . -B build \\
    -DCMAKE_BUILD_TYPE=Release \\
    -DMAYA_ENABLE_CUDA=ON \\
    -DCMAKE_CUDA_ARCHITECTURES="$GPU_CC" \\
    -DMAYA_BUILD_TESTS=OFF \\
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \\
    -DCUDAToolkit_ROOT=/usr/local/cuda
  CPU_COUNT="$(nproc 2>/dev/null || echo 4)"
  RAM_GIB="$(awk '/MemTotal:/ {{printf "%d", $2/1048576}}' /proc/meminfo 2>/dev/null || echo 32)"
  RAM_JOBS=$(( RAM_GIB / 2 ))
  [ "$RAM_JOBS" -lt 1 ] && RAM_JOBS=1
  BUILD_JOBS="$CPU_COUNT"
  [ "$BUILD_JOBS" -gt "$RAM_JOBS" ] && BUILD_JOBS="$RAM_JOBS"
  [ "$BUILD_JOBS" -gt 24 ] && BUILD_JOBS=24
  cmake --build build --target maya-ik2 -j "$BUILD_JOBS"
  {drive_bin_save}
fi

{drive_model_restore}

if [ ! -f {shlex.quote(gguf_local)} ]; then
  echo "[maya-ik2] Downloading {model.hf_repo} ({gguf_file})..."
{gguf_dl_block}
fi

{drafter_download_block}

{ablate_download_block}

if [ ! -f {shlex.quote(f'{model_dir}/ik2/tokenizer/tokenizer.json')} ]; then
  echo "[maya-ik2] Extracting tokenizer from GGUF..."
  python3 {shlex.quote(f'{maya_dir}/tools/strata_tokenizer.py')} \\
    --gguf {shlex.quote(gguf_local)} \\
    --out {shlex.quote(f'{model_dir}/ik2')} \\
    --chat-template {shlex.quote(f'{maya_dir}/tools/ik2/chat_template.jinja')} \\
    --check
fi

{drive_model_save}

printf '%s\\n' {cfg_json_q} > /content/maya-config.json

pkill -f "serve/server.py" 2>/dev/null || true
pkill -f "build/maya" 2>/dev/null || true
sleep 1

{build_metrics_sidecar_block()}

echo "[maya-ik2] Starting Maya IK2 server on 127.0.0.1:{remote_port}..."
nohup python3 {shlex.quote(f'{maya_dir}/serve/server.py')} \\
  --engine maya \\
  --config /content/maya-config.json \\
  --host 127.0.0.1 \\
  --port {remote_port} \\
  > /content/maya-server.log 2>&1 < /dev/null &
SRV_PID=$!

for i in $(seq 1 210); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    tail -n 50 /content/maya-server.log >&2 || true
    echo "[maya-ik2] Server exited unexpectedly" >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:{remote_port}/v1/models" >/dev/null 2>&1; then
    echo "[maya-ik2] Server ready on 127.0.0.1:{remote_port}"
    exit 0
  fi
  if [ $((i % 10)) -eq 0 ]; then
    echo "[maya-ik2] Still loading GGUF weights into VRAM ($((i * 2))s)..."
  fi
  sleep 2
done

tail -n 50 /content/maya-server.log >&2 || true
echo "[maya-ik2] Server timed out waiting for /v1/models" >&2
exit 1
""".strip()
