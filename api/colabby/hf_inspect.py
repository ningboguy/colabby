"""Hugging Face URL parsing and metadata auto-prefill for Models & LoRAs."""

from __future__ import annotations

from pathlib import Path
import os
import re
from typing import Any
from urllib.parse import urlparse

import httpx

_REPO_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9._-]+")


def parse_hf_url(url_or_repo: str) -> tuple[str, str | None]:
    """Parse a Hugging Face URL or `owner/repo` string into `(repo_id, selected_file)`."""
    raw = url_or_repo.strip()
    if not raw:
        raise ValueError("Please enter a Hugging Face URL or owner/repo.")

    selected_file: str | None = None
    if raw.startswith(("http://", "https://")):
        parsed = urlparse(raw)
        host = (parsed.netloc or "").lower()
        if host not in ("huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"):
            raise ValueError(f"Expected a huggingface.co URL, got host '{host}'.")
        path = parsed.path.strip("/")
    else:
        path = raw.split("?", 1)[0].split("#", 1)[0].strip("/")

    parts = [p for p in path.split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"Invalid Hugging Face repo identifier: '{url_or_repo}'")

    # Skip optional prefix like `models/owner/repo`
    if parts[0] == "models" and len(parts) >= 3:
        parts = parts[1:]

    owner, repo = parts[0], parts[1]
    if not _REPO_PART_RE.match(owner) or not _REPO_PART_RE.match(repo):
        raise ValueError(f"Invalid Hugging Face repo '{owner}/{repo}'.")

    if len(parts) >= 5 and parts[2] in ("blob", "resolve"):
        selected_file = "/".join(parts[4:])
    elif len(parts) >= 5 and parts[2] == "tree":
        tail = "/".join(parts[4:])
        if "." in Path(tail).name:
            selected_file = tail

    return f"{owner}/{repo}", selected_file


def _make_slug(repo_name: str) -> str:
    slug = _SLUG_CLEAN_RE.sub("-", repo_name.lower()).strip(".-_")
    if len(slug) < 2:
        slug = "hf-model"
    return slug[:80]


def _extract_base_model(api_payload: dict[str, Any]) -> str:
    card = api_payload.get("cardData") or {}
    if isinstance(card, dict):
        bm = card.get("base_model")
        if isinstance(bm, str) and bm.strip():
            return bm.strip()
        if isinstance(bm, list) and bm:
            return str(bm[0]).strip()
    for tag in api_payload.get("tags") or []:
        t = str(tag)
        if t.startswith("base_model:") and not t.startswith(
            ("base_model:adapter:", "base_model:finetune:")
        ):
            return t.split("base_model:", 1)[1].strip()
    return ""


def _recommended_gpu_for_size(size_gb: float) -> tuple[str, int]:
    if size_gb <= 12.0:
        return "T4", 16
    if size_gb <= 22.0:
        return "L4", 24
    if size_gb <= 36.0:
        return "A100", 40
    return "G4", 96


def infer_model_metadata(
    repo_id: str,
    api_payload: dict[str, Any],
    *,
    selected_file: str | None = None,
) -> dict[str, Any]:
    """Infer Colabby catalog fields and LoRA metadata from HF `/api/models/{repo}` JSON."""
    repo_name = repo_id.split("/", 1)[1]
    tags = [str(t).lower() for t in (api_payload.get("tags") or [])]
    pipeline_tag = str(api_payload.get("pipeline_tag") or "").lower()
    card = api_payload.get("cardData") or {}
    instance_prompt = (
        str(card.get("instance_prompt") or "").strip() if isinstance(card, dict) else ""
    )
    base_model = _extract_base_model(api_payload)
    is_lora = "lora" in tags or any("adapter" in t for t in tags)

    siblings = api_payload.get("siblings") or []
    gguf_files: list[dict[str, Any]] = []
    safetensors_files: list[dict[str, Any]] = []
    size_by_file: dict[str, int] = {}

    for sib in siblings:
        if not isinstance(sib, dict):
            continue
        rfn = str(sib.get("rfilename") or "")
        if not rfn:
            continue
        size_bytes = int(sib.get("size") or (sib.get("lfs") or {}).get("size") or 0)
        size_by_file[rfn] = size_bytes
        low = rfn.lower()
        entry = {"filename": rfn, "size_gb": round(size_bytes / (1024**3), 2)}
        if low.endswith(".gguf"):
            gguf_files.append(entry)
        elif low.endswith(".safetensors"):
            safetensors_files.append(entry)

    is_media_pipeline = pipeline_tag in {
        "text-to-image",
        "image-to-image",
        "text-to-video",
        "image-to-video",
    } or any(t in tags for t in ("comfyui", "diffusers", "lora", "diffusion-single-file"))

    engine_config: dict[str, Any] = {}
    if gguf_files:
        engine = "llamacpp"
        chosen_gguf = None
        if selected_file and selected_file.lower().endswith(".gguf"):
            chosen_gguf = selected_file
        else:
            q4 = next(
                (g["filename"] for g in gguf_files if "q4_k_m" in g["filename"].lower()), None
            )
            chosen_gguf = q4 or gguf_files[0]["filename"]
        engine_config["gguf_pattern"] = (
            "*Q4_K_M*.gguf"
            if "q4_k_m" in chosen_gguf.lower() and not selected_file
            else Path(chosen_gguf).name
        )
        raw_bytes = size_by_file.get(chosen_gguf, 0)
    elif "exl3" in repo_id.lower() or "exl3" in tags:
        engine = "maya"
        raw_bytes = sum(size_by_file.get(s["filename"], 0) for s in safetensors_files)
    elif is_media_pipeline:
        engine = "comfyui"
        if selected_file and selected_file.lower().endswith(".safetensors"):
            raw_bytes = size_by_file.get(selected_file, 0)
            subfolder = "loras" if is_lora else "checkpoints"
            if "diffusion_models/" in selected_file:
                subfolder = "diffusion_models"
            engine_config["weights"] = [
                {"subfolder": subfolder, "hf_repo": repo_id, "filename": selected_file}
            ]
        elif safetensors_files:
            raw_bytes = sum(size_by_file.get(s["filename"], 0) for s in safetensors_files)
        else:
            raw_bytes = int(api_payload.get("usedStorage") or 0)
    else:
        engine = "vllm"
        raw_bytes = sum(size_by_file.get(s["filename"], 0) for s in safetensors_files)

    if raw_bytes <= 0:
        raw_bytes = int(api_payload.get("usedStorage") or 0)
    size_gb = max(0.1, round(raw_bytes / (1024**3), 1)) if raw_bytes > 0 else 10.0

    rec_gpu, min_vram = _recommended_gpu_for_size(size_gb)
    if engine == "comfyui" and size_gb >= 12.0 and rec_gpu == "T4":
        rec_gpu, min_vram = "L4", 24

    desc_parts: list[str] = []
    if is_lora:
        desc_parts.append(
            f"LoRA adapter for {base_model}" if base_model else "Diffusion LoRA adapter"
        )
    elif pipeline_tag:
        desc_parts.append(pipeline_tag)
    if base_model and not is_lora:
        desc_parts.append(f"base: {base_model}")
    if gguf_files:
        desc_parts.append(f"{len(gguf_files)} GGUF file(s)")
    elif safetensors_files:
        desc_parts.append(f"{len(safetensors_files)} safetensors file(s)")
    description = (
        " · ".join(desc_parts) if desc_parts else f"Imported from Hugging Face ({repo_id})"
    )

    default_selected = selected_file
    if not default_selected and is_lora and safetensors_files:
        default_selected = str(safetensors_files[0]["filename"])

    return {
        "hf_repo": repo_id,
        "slug": _make_slug(repo_name),
        "name": repo_name.replace("_", " "),
        "engine": engine,
        "recommended_gpu": rec_gpu,
        "size_gb": size_gb,
        "min_vram_gb": min_vram,
        "storage_policy": "ephemeral_hf" if engine == "comfyui" else "drive_cached",
        "description": description,
        "is_lora": is_lora,
        "base_model": base_model,
        "instance_prompt": instance_prompt,
        "selected_file": default_selected or "",
        "safetensors_files": safetensors_files,
        "gguf_files": gguf_files,
        "engine_config": engine_config,
    }


async def inspect_hf_repo(url_or_repo: str, *, hf_token: str = "") -> dict[str, Any]:
    """Fetch Hugging Face repo metadata (using optional HF_TOKEN) and return prefilled fields."""
    repo_id, selected_file = parse_hf_url(url_or_repo)
    url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
    token = (hf_token or os.environ.get("HF_TOKEN") or "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True, headers=headers) as client:
        resp = await client.get(url)
    if resp.status_code in (401, 403):
        raise LookupError(
            f"Hugging Face repository '{repo_id}' is gated or private. Set HF_TOKEN in .env to access it."
        )
    if resp.status_code == 404:
        raise LookupError(
            f"Hugging Face repository '{repo_id}' not found (or private — set HF_TOKEN in .env)."
        )
    if resp.status_code >= 400:
        raise RuntimeError(f"Hugging Face API error ({resp.status_code}): {resp.text[:200]}")
    payload = resp.json()
    return infer_model_metadata(repo_id, payload, selected_file=selected_file)
