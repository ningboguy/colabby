"""Background ComfyUI media job queue, tunnel execution, and output persistence."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
import random
import re
import shlex
import shutil
import time
from typing import Any
from urllib.parse import quote
import uuid

from ..colab.tunnel import control_socket_path
from ..config import Settings
from ..db import Database, utc_now_iso
from ..engines.download_helper import build_hf_env_setup
from ..hf_inspect import inspect_hf_repo, parse_hf_url
from ..orchestrator import OrchestratorError, SessionOrchestrator
from ..schemas import (
    CreateMediaJobRequest,
    GpuTier,
    LifecycleMode,
    MediaJobRecord,
    MediaJobStatus,
    MediaKind,
    SessionKind,
    SessionRecord,
    SessionStatus,
    StartSessionRequest,
    StoragePolicy,
    UpdateLifecycleRequest,
)
from .workflows import compile_comfyui_prompt, get_workflow_preset


_COMFY_STEP_RE = re.compile(r"(\d+)/(\d+)\s+\[([^\]]+)\]")


class MediaConflictError(Exception):
    """Raised when an active LLM session occupies the single GPU without confirmation."""


class MediaService:
    """Executes queued ComfyUI image/video jobs on on-demand Colab GPUs."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        orchestrator: SessionOrchestrator,
    ) -> None:
        self.settings = settings
        self.db = db
        self.orchestrator = orchestrator
        self._worker_task: asyncio.Task[None] | None = None
        self._queue_lock = asyncio.Lock()
        self._installed_loras: set[tuple[str, str]] = set()

    @property
    def inputs_dir(self) -> Path:
        """Directory storing uploaded user reference/start images."""
        path = self.settings.media_path / "inputs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def outputs_dir(self) -> Path:
        """Directory storing downloaded generated images and videos per job ID."""
        path = self.settings.media_path / "outputs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def resolve_input_file(self, filename: str) -> Path:
        """Validate single-segment filename inside `inputs_dir`."""
        clean = Path(filename).name
        if not clean or clean != filename:
            raise ValueError("Invalid filename")
        return self.inputs_dir / clean

    def resolve_output_file(self, job_id: str, filename: str) -> Path:
        """Validate single-segment job ID and filename inside `outputs_dir`."""
        clean_id = Path(job_id).name
        clean_name = Path(filename).name
        if not clean_id or clean_id != job_id or not clean_name or clean_name != filename:
            raise ValueError("Invalid output path")
        return self.outputs_dir / clean_id / clean_name

    def _infer_custom_kind(self, graph: dict[str, Any] | None) -> MediaKind:
        if not graph:
            return MediaKind.IMAGE
        text = str(graph)
        if any(m in text for m in ("SaveWEBM", "SaveVideo", "VHS_VideoCombine", "LTXV", "Wan")):
            return MediaKind.VIDEO
        return MediaKind.IMAGE

    async def enqueue_job(self, req: CreateMediaJobRequest) -> MediaJobRecord:
        """Validate inputs, enforce single-GPU guard, persist job, and start worker."""
        async with self._queue_lock:
            preset = get_workflow_preset(req.workflow_id)
            if preset is None:
                raise ValueError(f"Unknown workflow preset: {req.workflow_id}")

            model_slug = req.model_slug or preset.model_slug
            model = self.db.get_model(model_slug)
            if model is None:
                raise ValueError(f"Unknown model slug: {model_slug}")

            if preset.requires_image and not req.input_image:
                raise ValueError(f"Workflow '{preset.name}' requires an uploaded input image.")

            if preset.mode == "custom" and not req.custom_workflow_json:
                raise ValueError("Custom workflow requires a valid ComfyUI API JSON graph.")

            if req.input_image:
                src_path = self.resolve_input_file(req.input_image)
                if not src_path.is_file():
                    raise ValueError(f"Uploaded input image not found: {req.input_image}")

            active_llm = self.orchestrator.get_active_llm_session()
            if active_llm is not None:
                if not req.stop_active_llm:
                    raise MediaConflictError(
                        f"Text LLM session '{active_llm.model_slug}' ({active_llm.id}) is currently "
                        "using the GPU. Confirm stopping it before generating media."
                    )
                await self.orchestrator.stop_session(
                    active_llm.id,
                    reason="Stopped to run Image/Video Studio job",
                )

            seed = req.seed if req.seed is not None else random.randint(1, 2**31 - 1)
            gpu_tier = req.gpu_tier or preset.recommended_gpu or model.recommended_gpu
            kind = (
                self._infer_custom_kind(req.custom_workflow_json)
                if preset.mode == "custom"
                else preset.kind
            )

            params = req.model_dump(exclude={"custom_workflow_json"})
            if req.preview_mode and kind == MediaKind.VIDEO:
                params["frames"] = min(req.frames, 17)
                params["steps"] = min(req.steps, 12)
            detail = (
                f"[Preview {params['frames']}f/{params['steps']}s] Queued for GPU allocation"
                if req.preview_mode and kind == MediaKind.VIDEO
                else "Queued for GPU allocation"
            )

            job = MediaJobRecord(
                id=uuid.uuid4().hex[:12],
                workflow_id=preset.id,
                kind=kind,
                model_slug=model_slug,
                gpu_tier=gpu_tier,
                run_once=req.run_once,
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                params=params,
                input_files=[req.input_image] if req.input_image else [],
                output_files=[],
                status=MediaJobStatus.QUEUED,
                progress_pct=0.0,
                progress_detail=detail,
                seed=seed,
                created_at=utc_now_iso(),
            )
            # Keep raw custom JSON in params if present so worker can compile it later.
            if req.custom_workflow_json is not None:
                job.params["custom_workflow_json"] = req.custom_workflow_json

            self.db.create_media_job(job)
            self._ensure_worker()
            return job

    def _ensure_worker(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        """Stop the background media worker on shutdown."""
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker_task
        self._worker_task = None

    async def wait_for_job(self, job_id: str, *, timeout_sec: float = 600.0) -> MediaJobRecord:
        """Poll until a media job enters a terminal state or timeout expires."""
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            job = self.db.get_media_job(job_id)
            if job is None:
                raise ValueError(f"Media job not found: {job_id}")
            if job.status in (
                MediaJobStatus.COMPLETED,
                MediaJobStatus.FAILED,
                MediaJobStatus.CANCELLED,
            ):
                return job
            await asyncio.sleep(0.15 if self.orchestrator.provider.is_mock else 1.0)
        raise TimeoutError(f"Timed out waiting for media job {job_id}")

    async def cancel_job(self, job_id: str) -> MediaJobRecord:
        """Cancel a queued or running media generation job."""
        job = self.db.get_media_job(job_id)
        if job is None:
            raise ValueError(f"Media job not found: {job_id}")
        if job.status in (
            MediaJobStatus.COMPLETED,
            MediaJobStatus.FAILED,
            MediaJobStatus.CANCELLED,
        ):
            return job

        updated = self.db.update_media_job(
            job_id,
            status=MediaJobStatus.CANCELLED,
            progress_detail="Cancelled by user",
            completed_at=utc_now_iso(),
        )
        if job.status == MediaJobStatus.RUNNING and self.orchestrator.tunnel.healthy:
            with suppress(Exception):
                async with self.orchestrator.tunnel.make_client(timeout=5.0) as client:
                    await client.post("/interrupt")
        assert updated is not None
        return updated

    def delete_job(self, job_id: str) -> bool:
        """Remove job row and generated local output files."""
        out_dir = self.outputs_dir / Path(job_id).name
        if out_dir.is_dir():
            shutil.rmtree(out_dir, ignore_errors=True)
        return self.db.delete_media_job(job_id)

    async def _ensure_media_session(self, job: MediaJobRecord) -> SessionRecord:
        """Reuse healthy ComfyUI session or boot one for `job.model_slug`."""
        active_llm = self.orchestrator.get_active_llm_session()
        if active_llm is not None:
            raise RuntimeError(
                f"Text LLM session {active_llm.id} started while media job was queued."
            )

        desired_mode = LifecycleMode.RUN_ONCE if job.run_once else LifecycleMode.IDLE_AUTO_STOP
        idle_min = int(job.params.get("idle_timeout_min") or 15)
        storage_raw = job.params.get("storage_policy")
        storage_policy = StoragePolicy(str(storage_raw)) if storage_raw else None

        active_media = self.orchestrator.get_active_media_session()
        if active_media is not None:
            if active_media.model_slug != job.model_slug:
                await self.orchestrator.stop_session(
                    active_media.id,
                    reason=f"Switching ComfyUI model to {job.model_slug}",
                )
                if not self.orchestrator.provider.is_mock:
                    await asyncio.sleep(3.0)
                active_media = None
            else:
                if active_media.lifecycle_mode != desired_mode:
                    await self.orchestrator.update_lifecycle(
                        active_media.id,
                        UpdateLifecycleRequest(
                            lifecycle_mode=desired_mode,
                            idle_timeout_min=idle_min,
                        ),
                    )
                session = active_media

        if active_media is None:
            raw_fallbacks = job.params.get("fallback_gpu_tiers") or []
            fallback_tiers = [GpuTier(str(t)) for t in raw_fallbacks if t]
            session = await self.orchestrator.start_llm_session(
                StartSessionRequest(
                    model_slug=job.model_slug,
                    gpu_tier=job.gpu_tier,
                    fallback_gpu_tiers=fallback_tiers,
                    storage_policy=storage_policy,
                    lifecycle_mode=desired_mode,
                    idle_timeout_min=idle_min,
                    max_duration_min=180,
                    cu_budget_cap=25.0,
                )
            )

        self.db.update_media_job(job.id, session_id=session.id)
        poll_sec = 0.1 if self.orchestrator.provider.is_mock else 1.5
        last_detail = ""

        while True:
            latest = self.db.get_media_job(job.id)
            if latest is None or latest.status == MediaJobStatus.CANCELLED:
                raise asyncio.CancelledError("Job cancelled while waiting for GPU")

            cur = self.db.get_session(session.id)
            if cur is None:
                raise RuntimeError("ComfyUI session disappeared while booting")
            if cur.status == SessionStatus.RUNNING:
                if not self.orchestrator.tunnel.healthy:
                    ok = await self.orchestrator.tunnel.start(
                        cur.colab_session_name,
                        cur.model_slug,
                        remote_port=cur.remote_port,
                        health_path="/system_stats",
                        wait_timeout=30.0,
                    )
                    if not ok:
                        raise RuntimeError("Failed to reconnect SSH tunnel to running ComfyUI.")
                return cur
            if cur.status in (SessionStatus.FAILED, SessionStatus.STOPPED):
                raise RuntimeError(cur.error_message or cur.status_detail or "GPU startup failed")

            if cur.status_detail and cur.status_detail != last_detail:
                last_detail = cur.status_detail
                self.db.update_media_job(
                    job.id,
                    progress_pct=15.0 if cur.status == SessionStatus.LOADING else 5.0,
                    progress_detail=cur.status_detail,
                )
            await asyncio.sleep(poll_sec)

    async def _run_job(self, job: MediaJobRecord) -> None:
        started_monotonic = time.monotonic()
        self.db.update_media_job(
            job.id,
            status=MediaJobStatus.BOOTING_GPU,
            progress_pct=5.0,
            progress_detail="Allocating Colab GPU for ComfyUI...",
            started_at=utc_now_iso(),
        )

        session: SessionRecord | None = None
        try:
            session = await self._ensure_media_session(job)

            latest = self.db.get_media_job(job.id)
            if latest is None or latest.status == MediaJobStatus.CANCELLED:
                return

            self.db.update_media_job(
                job.id,
                status=MediaJobStatus.RUNNING,
                progress_pct=35.0,
                progress_detail="Preparing ComfyUI workflow...",
            )

            uploaded_name: str | None = None
            if job.input_files:
                local_input = self.resolve_input_file(job.input_files[0])
                async with self.orchestrator.tunnel.make_client(timeout=60.0) as client:
                    with local_input.open("rb") as fh:
                        up_resp = await client.post(
                            "/upload/image",
                            files={"image": (local_input.name, fh, "application/octet-stream")},
                            data={"overwrite": "true"},
                        )
                    up_resp.raise_for_status()
                    uploaded_name = str(up_resp.json().get("name") or local_input.name)

            preset = get_workflow_preset(job.workflow_id)
            if preset is None:
                raise RuntimeError(f"Preset not found: {job.workflow_id}")

            req_obj = CreateMediaJobRequest.model_validate(job.params)
            lora_basename: str | None = None
            if req_obj.lora_repo and req_obj.lora_repo.strip():
                lora_basename = await self._ensure_lora_on_runtime(job, session, req_obj)

            graph = compile_comfyui_prompt(
                preset,
                req_obj,
                seed=job.seed,
                uploaded_image_name=uploaded_name,
                lora_name=lora_basename,
            )

            self.orchestrator.record_activity(session.id)
            async with self.orchestrator.tunnel.make_client(timeout=60.0) as client:
                prompt_resp = await client.post("/prompt", json={"prompt": graph})
                if prompt_resp.status_code >= 400:
                    raise RuntimeError(f"ComfyUI rejected workflow: {prompt_resp.text}")
                prompt_id = str(prompt_resp.json()["prompt_id"])

            self.db.update_media_job(
                job.id,
                progress_pct=45.0,
                progress_detail="Sampling in ComfyUI...",
            )

            history_entry: dict[str, Any] | None = None
            poll_sec = 0.05 if self.orchestrator.provider.is_mock else 1.5
            while True:
                check = self.db.get_media_job(job.id)
                if check is None or check.status == MediaJobStatus.CANCELLED:
                    return

                self.orchestrator.record_activity(session.id)
                async with self.orchestrator.tunnel.make_client(timeout=20.0) as client:
                    hist_resp = await client.get(f"/history/{prompt_id}")
                    if hist_resp.status_code == 200:
                        hist_data = hist_resp.json()
                        if prompt_id in hist_data:
                            history_entry = hist_data[prompt_id]
                            break

                    q_resp = await client.get("/queue")
                    if q_resp.status_code == 200:
                        q_data = q_resp.json()
                        running_ids = [
                            item[1] for item in q_data.get("queue_running", []) if len(item) > 1
                        ]
                        if prompt_id in running_ids:
                            pct = 70.0
                            detail = "ComfyUI is generating..."
                            with suppress(Exception):
                                logs_resp = await client.get("/internal/logs")
                                if logs_resp.status_code == 200:
                                    matches = _COMFY_STEP_RE.findall(logs_resp.text[-2500:])
                                    if matches:
                                        cur_s, tot_s, timing = matches[-1]
                                        cur_i, tot_i = int(cur_s), max(1, int(tot_s))
                                        if cur_i <= tot_i:
                                            pct = round(45.0 + (cur_i / tot_i) * 50.0, 1)
                                            detail = f"Sampling step {cur_i}/{tot_i} ({timing})"
                            self.db.update_media_job(
                                job.id,
                                progress_pct=pct,
                                progress_detail=detail,
                            )
                await asyncio.sleep(poll_sec)

            status_info = (history_entry or {}).get("status") or {}
            if status_info.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution failed: {status_info.get('messages')}")

            outputs_map = (history_entry or {}).get("outputs") or {}
            output_names: list[str] = []
            job_out_dir = self.outputs_dir / job.id
            job_out_dir.mkdir(parents=True, exist_ok=True)

            async with self.orchestrator.tunnel.make_client(timeout=120.0) as client:
                for node_out in outputs_map.values():
                    if not isinstance(node_out, dict):
                        continue
                    for bucket in ("images", "videos", "gifs"):
                        for item in node_out.get(bucket) or []:
                            fname = str(item.get("filename") or "")
                            if not fname:
                                continue
                            view_resp = await client.get(
                                "/view",
                                params={
                                    "filename": fname,
                                    "subfolder": str(item.get("subfolder") or ""),
                                    "type": str(item.get("type") or "output"),
                                },
                            )
                            view_resp.raise_for_status()
                            safe_name = Path(fname).name
                            (job_out_dir / safe_name).write_bytes(view_resp.content)
                            output_names.append(safe_name)

            if not output_names:
                raise RuntimeError("ComfyUI finished without producing any image or video outputs.")

            elapsed = round(time.monotonic() - started_monotonic, 2)
            self.db.update_media_job(
                job.id,
                status=MediaJobStatus.COMPLETED,
                output_files=output_names,
                progress_pct=100.0,
                progress_detail=f"Completed ({len(output_names)} file{'s' if len(output_names) != 1 else ''}) in {elapsed:.1f}s",
                elapsed_sec=elapsed,
                completed_at=utc_now_iso(),
            )
        except asyncio.CancelledError:
            self.db.update_media_job(
                job.id,
                status=MediaJobStatus.CANCELLED,
                progress_detail="Cancelled",
                completed_at=utc_now_iso(),
            )
        except Exception as exc:
            elapsed = round(time.monotonic() - started_monotonic, 2)
            self.db.update_media_job(
                job.id,
                status=MediaJobStatus.FAILED,
                progress_detail="Failed",
                error_message=str(exc),
                elapsed_sec=elapsed,
                completed_at=utc_now_iso(),
            )
        finally:
            if session is not None and job.run_once and not self.db.get_queued_media_jobs():
                cur = self.db.get_session(session.id)
                if cur is not None and cur.status not in (
                    SessionStatus.STOPPED,
                    SessionStatus.FAILED,
                ):
                    with suppress(OrchestratorError, Exception):
                        await self.orchestrator.stop_session(
                            session.id,
                            reason="Run-once media job completed",
                        )

    async def _ensure_lora_on_runtime(
        self,
        job: MediaJobRecord,
        session: SessionRecord,
        req_obj: CreateMediaJobRequest,
    ) -> str:
        """Resolve a Hugging Face LoRA URL/repo and download it into ComfyUI's loras folder."""
        assert req_obj.lora_repo is not None
        repo_id, url_file = parse_hf_url(req_obj.lora_repo)
        relpath = (req_obj.lora_filename or "").strip() or url_file
        if not relpath:
            if self.orchestrator.provider.is_mock:
                relpath = "mock_lora.safetensors"
            else:
                meta = await inspect_hf_repo(repo_id, hf_token=self.settings.hf_token)
                st_files = meta.get("safetensors_files") or []
                if not st_files:
                    raise RuntimeError(f"No .safetensors LoRA file found in {repo_id}")
                relpath = str(st_files[0]["filename"])

        basename = Path(relpath).name
        safe_repo = re.sub(r"[^A-Za-z0-9._-]+", "_", repo_id.replace("/", "__"))
        stored_name = f"{safe_repo}__{basename}"
        if self.orchestrator.provider.is_mock:
            return stored_name
        if (session.id, stored_name) in self._installed_loras:
            return stored_name

        self.db.update_media_job(
            job.id,
            progress_pct=38.0,
            progress_detail=f"Downloading LoRA {basename}...",
        )
        encoded_path = quote(relpath.lstrip("/"), safe="/")
        dl_url = f"https://huggingface.co/{repo_id}/resolve/main/{encoded_path}"
        dest_q = shlex.quote(f"/content/ComfyUI/models/loras/{stored_name}")
        url_q = shlex.quote(dl_url)
        hf_env_sh = build_hf_env_setup(self.settings.hf_token)
        script = f"""#!/usr/bin/env bash
set -euo pipefail
{hf_env_sh}
mkdir -p /content/ComfyUI/models/loras
if [ ! -f {dest_q} ]; then
  echo "[comfyui] Downloading LoRA {basename} from {repo_id}..."
  CURL_AUTH=()
  if [ -n "${{HF_TOKEN:-}}" ]; then CURL_AUTH=(-H "Authorization: Bearer $HF_TOKEN"); fi
  curl -fSL "${{CURL_AUTH[@]}}" -o {dest_q}.tmp {url_q}
  mv -f {dest_q}.tmp {dest_q}
  echo "[comfyui] LoRA ready: {stored_name}"
fi
""".strip()

        # When OpenSSH ControlMaster socket is open, run multiplexed over the active tunnel
        # with zero downtime. Fall back to pausing the tunnel only if no ControlMaster exists.
        has_mux = control_socket_path(session.colab_session_name).exists()
        paused_tunnel = False
        if not has_mux:
            await self.orchestrator.tunnel.stop()
            paused_tunnel = True
            await asyncio.sleep(1.5)
        try:
            res = None
            for attempt in range(3):
                seen_logs: list[str] = []

                async def _on_lora_log(ph: str, lvl: str, msg: str) -> None:
                    seen_logs.append(msg)
                    await self.orchestrator.emit_log(session.id, ph, lvl, msg)

                res = await self.orchestrator.provider.run_remote_script(
                    session.colab_session_name,
                    script,
                    on_log=_on_lora_log,
                    phase="lora",
                )
                if res.returncode == 0:
                    break
                joined = "\n".join(seen_logs)
                if "429" in joined or "Already-active SSH" in joined:
                    if not paused_tunnel:
                        await self.orchestrator.tunnel.stop()
                        paused_tunnel = True
                    await asyncio.sleep(2.5 * (attempt + 1))
                    continue
                break
            if res is None or res.returncode != 0:
                raise RuntimeError(f"Failed to download LoRA '{basename}' from {repo_id}")
            self._installed_loras.add((session.id, stored_name))
        finally:
            if paused_tunnel:
                reopened = await self.orchestrator.tunnel.start(
                    session.colab_session_name,
                    session.model_slug,
                    remote_port=session.remote_port,
                    health_path="/system_stats",
                    wait_timeout=30.0,
                )
                if not reopened:
                    raise RuntimeError("SSH tunnel did not recover after downloading LoRA.")
        return stored_name

    async def _worker_loop(self) -> None:
        while True:
            queued = self.db.get_queued_media_jobs()
            if not queued:
                break
            await self._run_job(queued[0])
