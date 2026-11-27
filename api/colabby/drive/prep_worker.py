"""Cheap CPU-runtime worker to download, optionally pack, and cache models to Google Drive."""

from __future__ import annotations

from collections import defaultdict
import json
import shlex

from ..engines.download_helper import build_hf_download_block, build_hf_env_setup
from ..schemas import EngineType, ModelRecord
from .vault import DriveVault


class PrepWorker:
    """Builds remote bash scripts for CPU-runtime Hugging Face -> Drive caching."""

    def __init__(self, vault: DriveVault, *, hf_token: str = "") -> None:
        self.vault = vault
        self.hf_token = hf_token

    def build_prep_script(self, model: ModelRecord, *, hf_token: str = "") -> str:
        """Build a bash script that downloads `model` on a Colab CPU VM and pushes to Drive."""
        hf_env_sh = build_hf_env_setup(hf_token or self.hf_token)
        drive_helpers = self.vault.build_remote_sync_helpers()
        hf_repo_py = json.dumps(model.hf_repo)
        slug_q = shlex.quote(model.slug)
        local_dir = f"/content/prep/{model.slug}"
        local_dir_q = shlex.quote(local_dir)
        local_dir_py = json.dumps(local_dir)

        pack_block = ""
        if model.engine == EngineType.MAYA:
            drafter_repo = str(model.engine_config.get("drafter_repo") or "")
            drafter_file = str(model.engine_config.get("drafter_file") or "")
            if drafter_repo and drafter_file:
                drafter_url = f"https://huggingface.co/{drafter_repo}/resolve/main/{drafter_file}"
                pack_block += f"""
mkdir -p /content/prep/drafters/{slug_q}
CURL_AUTH=()
if [ -n "${{HF_TOKEN:-}}" ]; then CURL_AUTH=(-H "Authorization: Bearer $HF_TOKEN"); fi
curl -fSL "${{CURL_AUTH[@]}}" -o /content/prep/drafters/{slug_q}/{shlex.quote(drafter_file)} {shlex.quote(drafter_url)}
colabby_drive_push /content/prep/drafters/{slug_q} "drafters/{model.slug}"
"""
            pack_block += f"""
if [ ! -d /content/project-maya ]; then
  git clone --depth 1 https://github.com/mw00/project-maya.git /content/project-maya
fi
if [ ! -f {local_dir_q}/pack/dense.bin ]; then
  python3 /content/project-maya/tools/exl3_pack.py --model {local_dir_q}
fi
"""

        manifest_json = json.dumps(
            {
                "slug": model.slug,
                "hf_repo": model.hf_repo,
                "engine": model.engine.value,
                "size_gb": model.size_gb,
            }
        )
        manifest_q = shlex.quote(manifest_json)

        gguf_pattern = str(model.engine_config.get("gguf_pattern") or "")
        weights_raw = model.engine_config.get("weights") or []
        weights = [w for w in weights_raw if isinstance(w, dict)]
        if model.engine == EngineType.COMFYUI and weights:
            grouped: dict[str, list[str]] = defaultdict(list)
            for item in weights:
                repo = str(item.get("hf_repo") or model.hf_repo)
                filename = str(item.get("filename") or "")
                if filename:
                    grouped[repo].append(filename)
            download_block = "\n".join(
                build_hf_download_block(repo, local_dir, filenames)
                for repo, filenames in grouped.items()
            )
        else:
            download_block = build_hf_download_block(
                model.hf_repo,
                local_dir,
                [gguf_pattern] if gguf_pattern else None,
            )

        return f"""#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:$PATH"

{hf_env_sh}
{drive_helpers}

echo "[prep] Installing huggingface_hub..."
pip -q install -U huggingface_hub hf_transfer

mkdir -p {local_dir_q}
echo "[prep] Downloading {model.hf_repo}..."
{download_block}

{pack_block}

printf '%s\\n' {manifest_q} > {local_dir_q}/colabby_manifest.json
echo "[prep] Uploading {model.slug} to Google Drive Vault..."
colabby_drive_push {local_dir_q} "models/{model.slug}"
echo "[prep] Done caching {model.slug} to Google Drive."
""".strip()
