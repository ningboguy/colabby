import { useCallback, useEffect, useState } from "react";
import {
  Download,
  ExternalLink,
  Film,
  Image as ImageIcon,
  Loader2,
  Shuffle,
  Sparkles,
  Trash2,
  Upload,
  Wand2,
  X,
} from "lucide-react";
import {
  api,
  ApiError,
  buildAuthHeaders,
  GpuTier,
  HfInspectResult,
  MediaJobRecord,
  MediaWorkflowPreset,
  ModelRecord,
  SessionRecord,
  SystemStatus,
} from "../api";

interface MediaStudioProps {
  status: SystemStatus | null;
  models: ModelRecord[];
  onRefresh: () => void;
  onSelectLogSession: (id: string) => void;
}

const ASPECT_PRESETS = [
  { label: "1:1 (1024)", w: 1024, h: 1024 },
  { label: "16:9 (1280×720)", w: 1280, h: 720 },
  { label: "9:16 (720×1280)", w: 720, h: 1280 },
  { label: "3:2 (768×512)", w: 768, h: 512 },
];

export function MediaStudio({
  status,
  models,
  onRefresh,
  onSelectLogSession,
}: MediaStudioProps) {
  const [presets, setPresets] = useState<MediaWorkflowPreset[]>([]);
  const [jobs, setJobs] = useState<MediaJobRecord[]>([]);
  const [comfyUrl, setComfyUrl] = useState("http://127.0.0.1:18100");
  const [activeMedia, setActiveMedia] = useState<SessionRecord | null>(null);
  const [activeLlm, setActiveLlm] = useState<SessionRecord | null>(null);

  const [workflowId, setWorkflowId] = useState("flux-schnell-t2i");
  const [prompt, setPrompt] = useState(
    "A cinematic photograph of a cozy neon ramen shop in Tokyo rain, shallow depth of field, 35mm film"
  );
  const [negativePrompt, setNegativePrompt] = useState("");
  const [showNeg, setShowNeg] = useState(false);
  const [gpuOverride, setGpuOverride] = useState<string>("");
  const [width, setWidth] = useState(1024);
  const [height, setHeight] = useState(1024);
  const [steps, setSteps] = useState(4);
  const [cfg, setCfg] = useState(1.0);
  const [denoise, setDenoise] = useState(0.65);
  const [seed, setSeed] = useState<string>("");
  const [frames, setFrames] = useState(49);
  const [fps, setFps] = useState(24);
  const [runOnce, setRunOnce] = useState(true);

  const [inputImageName, setInputImageName] = useState<string>("");
  const [inputPreviewUrl, setInputPreviewUrl] = useState<string>("");
  const [uploading, setUploading] = useState(false);

  const [showLora, setShowLora] = useState(false);
  const [loraRepoInput, setLoraRepoInput] = useState("");
  const [loraFilename, setLoraFilename] = useState("");
  const [loraStrength, setLoraStrength] = useState(0.85);
  const [loraInfo, setLoraInfo] = useState<HfInspectResult | null>(null);
  const [loraLoading, setLoraLoading] = useState(false);

  const [customJsonText, setCustomJsonText] = useState<string>(
    JSON.stringify(
      {
        "1": { class_type: "CheckpointLoaderSimple", inputs: { ckpt_name: "flux1-schnell-fp8.safetensors" } },
      },
      null,
      2
    )
  );

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [conflictMsg, setConflictMsg] = useState("");

  const selectedPreset = presets.find((p) => p.id === workflowId) || presets[0] || null;
  const presetModel = models.find((m) => m.slug === selectedPreset?.model_slug);

  const loadData = useCallback(async () => {
    const [wfRes, jobsRes] = await Promise.all([api.listMediaWorkflows(), api.listMediaJobs()]);
    setPresets(wfRes.workflows);
    setActiveMedia(wfRes.active_media_session ?? status?.active_media_session ?? null);
    setActiveLlm(wfRes.active_llm_session ?? status?.active_llm_session ?? null);
    setComfyUrl(wfRes.comfy_url);
    setJobs(jobsRes.jobs);
  }, [status?.active_llm_session, status?.active_media_session]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const hasActiveJobs = jobs.some(
    (j) => j.status === "queued" || j.status === "booting_gpu" || j.status === "running"
  );

  useEffect(() => {
    if (!hasActiveJobs && !activeMedia) return;
    const timer = setInterval(() => {
      void loadData();
    }, 2500);
    return () => clearInterval(timer);
  }, [hasActiveJobs, activeMedia, loadData]);

  const handlePresetChange = (nextId: string) => {
    setWorkflowId(nextId);
    const p = presets.find((x) => x.id === nextId);
    if (p) {
      setWidth(Number(p.defaults.width ?? 1024));
      setHeight(Number(p.defaults.height ?? 1024));
      setSteps(Number(p.defaults.steps ?? 4));
      setCfg(Number(p.defaults.cfg ?? 1.0));
      if (p.defaults.denoise !== undefined) setDenoise(Number(p.defaults.denoise));
      if (p.defaults.frames !== undefined) setFrames(Number(p.defaults.frames));
      if (p.defaults.fps !== undefined) setFps(Number(p.defaults.fps));
      setGpuOverride("");
    }
  };

  const handleUploadFile = async (file: File) => {
    setUploading(true);
    setError("");
    try {
      const res = await api.uploadMediaImage(file);
      setInputImageName(res.filename);
      setInputPreviewUrl(res.url);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
    }
  };

  const handleInspectLora = async (raw: string) => {
    const trimmed = raw.trim();
    if (!trimmed) {
      setLoraInfo(null);
      setLoraFilename("");
      return;
    }
    setLoraLoading(true);
    setError("");
    try {
      const info = await api.inspectHfModel(trimmed);
      setLoraInfo(info);
      setLoraRepoInput(info.hf_repo);
      if (info.selected_file) {
        setLoraFilename(info.selected_file);
      } else if (info.safetensors_files.length > 0) {
        setLoraFilename(info.safetensors_files[0].filename);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoraLoading(false);
    }
  };

  const submitJob = async (stopActiveLlm: boolean) => {
    setSubmitting(true);
    setError("");
    setConflictMsg("");
    try {
      let parsedCustom: Record<string, unknown> | undefined;
      if (selectedPreset?.mode === "custom") {
        parsedCustom = JSON.parse(customJsonText) as Record<string, unknown>;
      }
      await api.createMediaJob({
        workflow_id: workflowId,
        prompt,
        negative_prompt: negativePrompt,
        gpu_tier: (gpuOverride || undefined) as GpuTier | undefined,
        run_once: runOnce,
        idle_timeout_min: 15,
        stop_active_llm: stopActiveLlm,
        width,
        height,
        steps,
        cfg,
        denoise,
        seed: seed.trim() ? Number(seed) : null,
        frames,
        fps,
        input_image: inputImageName || null,
        custom_workflow_json: parsedCustom,
        lora_repo: loraRepoInput.trim() || null,
        lora_filename: loraFilename.trim() || null,
        lora_strength: loraStrength,
      });
      await loadData();
      onRefresh();
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) {
        setConflictMsg(e.message);
      } else {
        setError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleSendToImg2Video = async (job: MediaJobRecord, filename: string) => {
    setError("");
    try {
      const resp = await fetch(
        `/api/media/files/${encodeURIComponent(job.id)}/${encodeURIComponent(filename)}`,
        { credentials: "same-origin", headers: buildAuthHeaders() }
      );
      const blob = await resp.blob();
      const file = new File([blob], filename, { type: blob.type || "image/png" });
      const uploaded = await api.uploadMediaImage(file);
      setInputImageName(uploaded.filename);
      setInputPreviewUrl(uploaded.url);
      handlePresetChange("ltx-video-i2v");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleReuseSettings = (job: MediaJobRecord) => {
    handlePresetChange(job.workflow_id);
    setPrompt(job.prompt);
    setNegativePrompt(job.negative_prompt);
    setSeed(String(job.seed));
    if (typeof job.params.width === "number") setWidth(job.params.width);
    if (typeof job.params.height === "number") setHeight(job.params.height);
    if (typeof job.params.steps === "number") setSteps(job.params.steps);
    if (typeof job.params.cfg === "number") setCfg(job.params.cfg);
    if (typeof job.params.frames === "number") setFrames(job.params.frames);
    if (typeof job.params.fps === "number") setFps(job.params.fps);
    if (typeof job.params.lora_repo === "string" && job.params.lora_repo) {
      setShowLora(true);
      setLoraRepoInput(job.params.lora_repo);
      setLoraFilename(typeof job.params.lora_filename === "string" ? job.params.lora_filename : "");
      if (typeof job.params.lora_strength === "number") setLoraStrength(job.params.lora_strength);
    }
    setRunOnce(job.run_once);
  };

  const liveMedia = status?.active_media_session ?? activeMedia;
  const liveLlm = status?.active_llm_session ?? activeLlm;

  return (
    <div className="space-y-6">
      {/* ComfyUI GPU Session Banner */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-violet-500/15 text-violet-300 ring-1 ring-violet-500/30">
              <Sparkles className="h-4 w-4" />
            </div>
            <div>
              <div className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
                <span>ComfyUI Media Runtime</span>
                {liveMedia ? (
                  <span className="rounded-full bg-violet-500/20 px-2 py-0.5 text-[11px] font-medium text-violet-300 ring-1 ring-violet-500/30">
                    {liveMedia.gpu_tier} · {liveMedia.status}
                  </span>
                ) : (
                  <span className="rounded-full bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-400">
                    On-demand (0.00 CU/hr)
                  </span>
                )}
              </div>
              <p className="text-xs text-zinc-400">
                {liveMedia
                  ? `${liveMedia.model_slug} · ${
                      liveMedia.lifecycle_mode === "run_once"
                        ? "Run-Once (auto-stops after queue)"
                        : `Warm (${liveMedia.idle_timeout_min}m idle auto-stop)`
                    }`
                  : `Default GPU: ${selectedPreset?.recommended_gpu || "T4"} · Boots automatically when you click Generate.`}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {liveMedia && (
              <>
                <button
                  onClick={() => onSelectLogSession(liveMedia.id)}
                  className="rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-700"
                >
                  View GPU Logs
                </button>
                {liveMedia.status === "running" && (
                  <a
                    href={comfyUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-lg bg-violet-500/20 px-3 py-1.5 text-xs font-medium text-violet-200 ring-1 ring-violet-500/40 hover:bg-violet-500/30"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    Open ComfyUI UI
                  </a>
                )}
              </>
            )}
          </div>
        </div>

        {liveMedia?.status_detail && liveMedia.status !== "running" && (
          <div className="mt-3 space-y-1.5 text-xs">
            <div className="font-mono text-emerald-300">{liveMedia.status_detail}</div>
            {(() => {
              const m = liveMedia.status_detail.match(/(\d+(?:\.\d+)?)%/);
              if (!m) return null;
              const pct = Math.min(100, Math.max(0, Number(m[1])));
              return (
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                  <div
                    className="h-full rounded-full bg-emerald-400 transition-all duration-500"
                    style={{ width: `${pct}%` }}
                  />
                </div>
              );
            })()}
          </div>
        )}

        {liveLlm && !liveMedia && (
          <div className="mt-3 rounded-lg border border-amber-500/40 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
            Text LLM <strong>{liveLlm.model_slug}</strong> ({liveLlm.gpu_tier}) is currently using
            the single active GPU. Submitting a generation job will ask to stop it first.
          </div>
        )}
      </section>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-950/40 px-4 py-2.5 text-xs text-red-200">
          {error}
        </div>
      )}

      {conflictMsg && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-500/40 bg-amber-950/40 px-4 py-3 text-xs text-amber-200">
          <span>{conflictMsg}</span>
          <div className="flex gap-2">
            <button
              onClick={() => setConflictMsg("")}
              className="rounded-lg bg-zinc-800 px-3 py-1.5 text-zinc-200 hover:bg-zinc-700"
            >
              Cancel
            </button>
            <button
              onClick={() => void submitJob(true)}
              disabled={submitting}
              className="rounded-lg bg-violet-500 px-3 py-1.5 font-semibold text-white hover:bg-violet-400"
            >
              Stop Active LLM &amp; Generate
            </button>
          </div>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-5">
        {/* Composer Card (2 cols) */}
        <section className="space-y-4 rounded-xl border border-zinc-800 bg-zinc-900/60 p-5 lg:col-span-2">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-zinc-400">
              Image &amp; Video Composer
            </h2>
            {selectedPreset && (
              <span className="inline-flex items-center gap-1 rounded-full bg-violet-500/15 px-2.5 py-0.5 text-[11px] font-medium text-violet-300 ring-1 ring-violet-500/30">
                {selectedPreset.kind === "video" ? (
                  <Film className="h-3 w-3" />
                ) : (
                  <ImageIcon className="h-3 w-3" />
                )}
                {selectedPreset.kind === "video" ? "Video" : "Image"} · {selectedPreset.recommended_gpu}
              </span>
            )}
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-xs text-zinc-400">
              <label>Workflow Preset</label>
              {presetModel && (
                <span
                  className={
                    presetModel.drive_cached ? "text-emerald-400" : "text-zinc-500"
                  }
                >
                  {presetModel.drive_cached ? "Cached in Drive" : "Downloads on 1st run"}
                </span>
              )}
            </div>
            <select
              value={workflowId}
              onChange={(e) => handlePresetChange(e.target.value)}
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100"
            >
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
            {selectedPreset && (
              <p className="mt-1 text-[11px] text-zinc-500">{selectedPreset.description}</p>
            )}
          </div>

          <div>
            <label className="mb-1 block text-xs text-zinc-400">Prompt</label>
            <textarea
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Describe the image or video scene..."
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100"
            />
            <button
              type="button"
              onClick={() => setShowNeg(!showNeg)}
              className="mt-1 text-[11px] text-zinc-400 hover:text-zinc-200"
            >
              {showNeg ? "− Hide negative prompt" : "+ Negative prompt"}
            </button>
            {showNeg && (
              <textarea
                rows={2}
                value={negativePrompt}
                onChange={(e) => setNegativePrompt(e.target.value)}
                placeholder="Things to avoid..."
                className="mt-1.5 w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100"
              />
            )}
          </div>

          {(selectedPreset?.requires_image || selectedPreset?.mode === "custom") && (
            <div>
              <label className="mb-1 block text-xs text-zinc-400">
                Reference / Start Frame Image
              </label>
              {inputPreviewUrl ? (
                <div className="relative flex items-center gap-3 rounded-lg border border-zinc-700 bg-zinc-950 p-2">
                  <img
                    src={inputPreviewUrl}
                    alt="Reference input"
                    className="h-14 w-14 rounded object-cover"
                  />
                  <div className="min-w-0 flex-1 truncate text-xs text-zinc-300">
                    {inputImageName}
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setInputImageName("");
                      setInputPreviewUrl("");
                    }}
                    className="rounded p-1 text-zinc-400 hover:text-red-400"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              ) : (
                <label className="flex cursor-pointer items-center justify-center gap-2 rounded-lg border border-dashed border-zinc-700 bg-zinc-950/60 px-3 py-4 text-xs text-zinc-400 hover:border-violet-500/60 hover:text-zinc-200">
                  <Upload className="h-4 w-4 text-violet-400" />
                  <span>{uploading ? "Uploading..." : "Upload PNG / JPG / WEBP"}</span>
                  <input
                    type="file"
                    accept="image/png,image/jpeg,image/webp"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) void handleUploadFile(f);
                    }}
                  />
                </label>
              )}
            </div>
          )}

          {selectedPreset?.mode === "custom" && (
            <div>
              <label className="mb-1 block text-xs text-zinc-400">
                ComfyUI API Graph JSON
              </label>
              <textarea
                rows={5}
                value={customJsonText}
                onChange={(e) => setCustomJsonText(e.target.value)}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 p-2.5 font-mono text-[11px] text-zinc-200"
              />
            </div>
          )}

          <div>
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1 text-xs text-zinc-400">
              <span>Dimensions</span>
              <div className="flex flex-wrap gap-1">
                {ASPECT_PRESETS.map((a) => (
                  <button
                    key={a.label}
                    type="button"
                    onClick={() => {
                      setWidth(a.w);
                      setHeight(a.h);
                    }}
                    className={`rounded px-1.5 py-0.5 text-[10px] ${
                      width === a.w && height === a.h
                        ? "bg-violet-500/25 text-violet-200 ring-1 ring-violet-500/40"
                        : "bg-zinc-800 text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    {a.label}
                  </button>
                ))}
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <input
                type="number"
                step={16}
                value={width}
                onChange={(e) => setWidth(Number(e.target.value))}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100"
              />
              <input
                type="number"
                step={16}
                value={height}
                onChange={(e) => setHeight(Number(e.target.value))}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100"
              />
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2">
            <div>
              <label className="mb-1 block text-xs text-zinc-400">Steps</label>
              <input
                type="number"
                value={steps}
                onChange={(e) => setSteps(Number(e.target.value))}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-zinc-400">CFG</label>
              <input
                type="number"
                step="0.5"
                value={cfg}
                onChange={(e) => setCfg(Number(e.target.value))}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-zinc-400">GPU Tier</label>
              <select
                value={gpuOverride}
                onChange={(e) => setGpuOverride(e.target.value)}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-xs text-zinc-100"
              >
                <option value="">Auto ({selectedPreset?.recommended_gpu || "T4"})</option>
                <option value="T4">T4 (16GB)</option>
                <option value="L4">L4 (24GB)</option>
                <option value="A100">A100 (40GB)</option>
                <option value="G4">G4 (96GB)</option>
              </select>
            </div>
          </div>

          {selectedPreset?.mode === "i2i" && (
            <div>
              <label className="mb-1 block text-xs text-zinc-400">
                Denoise Strength ({denoise.toFixed(2)})
              </label>
              <input
                type="range"
                min="0.1"
                max="1.0"
                step="0.05"
                value={denoise}
                onChange={(e) => setDenoise(Number(e.target.value))}
                className="w-full accent-violet-500"
              />
            </div>
          )}

          {selectedPreset?.kind === "video" && (
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block text-xs text-zinc-400">Frames</label>
                <input
                  type="number"
                  value={frames}
                  onChange={(e) => setFrames(Number(e.target.value))}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-zinc-400">FPS</label>
                <input
                  type="number"
                  value={fps}
                  onChange={(e) => setFps(Number(e.target.value))}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
                />
              </div>
            </div>
          )}

          <div>
            <label className="mb-1 block text-xs text-zinc-400">Seed (blank = random)</label>
            <div className="flex gap-2">
              <input
                value={seed}
                onChange={(e) => setSeed(e.target.value)}
                placeholder="Random"
                className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100"
              />
              <button
                type="button"
                onClick={() => setSeed(String(Math.floor(Math.random() * 2147483647)))}
                className="inline-flex items-center gap-1 rounded-lg bg-zinc-800 px-2.5 py-1.5 text-xs text-zinc-300 hover:bg-zinc-700"
                title="Roll random seed"
              >
                <Shuffle className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {/* Optional Hugging Face LoRA Adapter */}
          <div className="rounded-lg border border-zinc-800 bg-zinc-950/60 p-3">
            <button
              type="button"
              onClick={() => setShowLora(!showLora)}
              className="flex w-full items-center justify-between text-xs font-medium text-zinc-300 hover:text-zinc-100"
            >
              <span>
                LoRA Adapter (Optional)
                {loraRepoInput.trim() && (
                  <span className="ml-2 rounded bg-violet-500/20 px-1.5 py-0.5 text-[10px] text-violet-300">
                    {loraFilename || loraRepoInput.trim()}
                  </span>
                )}
              </span>
              <span className="text-zinc-500">{showLora ? "−" : "+"}</span>
            </button>

            {showLora && (
              <div className="mt-2.5 space-y-2.5">
                <div className="flex gap-1.5">
                  <input
                    value={loraRepoInput}
                    onChange={(e) => setLoraRepoInput(e.target.value)}
                    onPaste={(e) => {
                      const pasted = e.clipboardData.getData("text").trim();
                      if (pasted.includes("huggingface.co/") || pasted.includes("hf.co/")) {
                        setLoraRepoInput(pasted);
                        void handleInspectLora(pasted);
                      }
                    }}
                    placeholder="Paste HF LoRA URL or owner/repo..."
                    className="min-w-0 flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
                  />
                  <button
                    type="button"
                    onClick={() => void handleInspectLora(loraRepoInput)}
                    disabled={loraLoading || !loraRepoInput.trim()}
                    className="inline-flex items-center gap-1 rounded-lg bg-zinc-800 px-2.5 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700 disabled:opacity-50"
                  >
                    <Wand2 className="h-3 w-3" />
                    {loraLoading ? "..." : "Fetch"}
                  </button>
                  {loraRepoInput && (
                    <button
                      type="button"
                      onClick={() => {
                        setLoraRepoInput("");
                        setLoraFilename("");
                        setLoraInfo(null);
                      }}
                      className="rounded-lg bg-zinc-800 px-2 py-1.5 text-zinc-400 hover:text-red-400"
                      title="Clear LoRA"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>

                {loraInfo && loraInfo.safetensors_files.length > 0 && (
                  <div>
                    <label className="mb-1 block text-[11px] text-zinc-400">LoRA Weight File</label>
                    <select
                      value={loraFilename}
                      onChange={(e) => setLoraFilename(e.target.value)}
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100"
                    >
                      {loraInfo.safetensors_files.map((f) => (
                        <option key={f.filename} value={f.filename}>
                          {f.filename} ({f.size_gb} GiB)
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                {loraInfo?.base_model &&
                  loraInfo.base_model.toLowerCase().includes("krea-2") &&
                  !workflowId.startsWith("krea2-") && (
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded border border-amber-500/40 bg-amber-950/30 px-2.5 py-1.5 text-[11px] text-amber-200">
                      <span>This LoRA targets {loraInfo.base_model}.</span>
                      <button
                        type="button"
                        onClick={() =>
                          handlePresetChange(
                            loraInfo.base_model.toLowerCase().includes("turbo")
                              ? "krea2-turbo-t2i"
                              : "krea2-raw-t2i"
                          )
                        }
                        className="rounded bg-violet-500 px-2 py-0.5 font-semibold text-white hover:bg-violet-400"
                      >
                        Switch to Krea-2
                      </button>
                    </div>
                  )}

                {loraInfo?.instance_prompt && (
                  <button
                    type="button"
                    onClick={() =>
                      setPrompt((prev) =>
                        prev.includes(loraInfo.instance_prompt)
                          ? prev
                          : `${loraInfo.instance_prompt}, ${prev}`
                      )
                    }
                    className="w-full rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-left text-[11px] text-violet-300 hover:bg-zinc-800"
                  >
                    + Insert trigger words: &ldquo;{loraInfo.instance_prompt}&rdquo;
                  </button>
                )}

                <div>
                  <label className="mb-1 block text-[11px] text-zinc-400">
                    LoRA Strength ({loraStrength.toFixed(2)})
                  </label>
                  <input
                    type="range"
                    min="0.0"
                    max="2.0"
                    step="0.05"
                    value={loraStrength}
                    onChange={(e) => setLoraStrength(Number(e.target.value))}
                    className="w-full accent-violet-500"
                  />
                </div>
              </div>
            )}
          </div>

          <label className="flex cursor-pointer items-start gap-2.5 rounded-lg border border-zinc-800 bg-zinc-950/60 p-3 text-xs">
            <input
              type="checkbox"
              checked={runOnce}
              onChange={(e) => setRunOnce(e.target.checked)}
              className="mt-0.5 h-4 w-4 rounded border-zinc-600 accent-violet-500"
            />
            <div>
              <div className="font-medium text-zinc-200">
                Auto-stop GPU after job finishes (Run Once)
              </div>
              <div className="text-[11px] text-zinc-400">
                Uncheck to keep GPU warm (15m idle) and continue to a new job immediately.
              </div>
            </div>
          </label>

          <button
            onClick={() => void submitJob(false)}
            disabled={submitting}
            className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-violet-500 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-violet-400 disabled:opacity-50"
          >
            {submitting ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            {liveMedia?.status === "running"
              ? "Enqueue Job on Warm GPU"
              : selectedPreset?.kind === "video"
              ? "Generate Video"
              : "Generate Image"}
          </button>
        </section>

        {/* Queue & Output Gallery Card (3 cols) */}
        <section className="space-y-4 rounded-xl border border-zinc-800 bg-zinc-900/60 p-5 lg:col-span-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-zinc-400">
              Generation Queue &amp; Gallery ({jobs.length})
            </h2>
          </div>

          {jobs.length === 0 ? (
            <div className="flex h-64 flex-col items-center justify-center rounded-lg border border-dashed border-zinc-800 text-center">
              <Sparkles className="mb-2 h-6 w-6 text-violet-400/70" />
              <p className="text-sm font-medium text-zinc-300">No generations yet</p>
              <p className="mt-1 max-w-xs text-xs text-zinc-500">
                Pick FLUX.1-schnell or a video workflow on the left and click Generate to run on
                Colab GPU.
              </p>
            </div>
          ) : (
            <div className="space-y-4">
              {jobs.map((job) => (
                <div
                  key={job.id}
                  className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-3.5"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2 text-xs">
                        <span className="font-mono text-zinc-400">{job.id}</span>
                        <span className="rounded bg-zinc-800 px-2 py-0.5 text-zinc-200">
                          {job.workflow_id}
                        </span>
                        <span
                          className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                            job.status === "completed"
                              ? "bg-emerald-500/15 text-emerald-300"
                              : job.status === "failed" || job.status === "cancelled"
                              ? "bg-red-500/15 text-red-300"
                              : "bg-violet-500/20 text-violet-300"
                          }`}
                        >
                          {job.status}
                        </span>
                        <span className="text-zinc-500">
                          {job.gpu_tier} · {job.run_once ? "run-once" : "keep warm"}
                        </span>
                      </div>
                      <p className="mt-1.5 line-clamp-2 text-xs text-zinc-200">{job.prompt}</p>
                    </div>

                    <div className="flex items-center gap-1.5">
                      {(job.status === "queued" ||
                        job.status === "booting_gpu" ||
                        job.status === "running") && (
                        <button
                          onClick={() => void api.cancelMediaJob(job.id).then(loadData)}
                          className="rounded bg-zinc-800 px-2 py-1 text-[11px] text-amber-300 hover:bg-zinc-700"
                        >
                          Cancel
                        </button>
                      )}
                      <button
                        onClick={() => handleReuseSettings(job)}
                        className="rounded bg-zinc-800 px-2 py-1 text-[11px] text-zinc-300 hover:bg-zinc-700"
                      >
                        Reuse
                      </button>
                      <button
                        onClick={() => void api.deleteMediaJob(job.id).then(loadData)}
                        className="rounded p-1 text-zinc-500 hover:text-red-400"
                        title="Delete job"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>

                  {(job.status === "queued" ||
                    job.status === "booting_gpu" ||
                    job.status === "running") && (
                    <div className="mt-2.5 space-y-1">
                      <div className="flex justify-between text-[11px] text-zinc-400">
                        <span className="font-mono text-emerald-300">
                          {job.progress_detail || "Working..."}
                        </span>
                        <span>{Math.round(job.progress_pct)}%</span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                        <div
                          className="h-full rounded-full bg-violet-400 transition-all duration-300"
                          style={{ width: `${Math.min(100, Math.max(4, job.progress_pct))}%` }}
                        />
                      </div>
                    </div>
                  )}

                  {job.error_message && (
                    <div className="mt-2 rounded bg-red-950/50 px-2.5 py-1.5 text-xs text-red-300">
                      {job.error_message}
                    </div>
                  )}

                  {job.output_files.length > 0 && (
                    <div className="mt-3 grid gap-3 sm:grid-cols-2">
                      {job.output_files.map((fname) => {
                        const url = `/api/media/files/${encodeURIComponent(job.id)}/${encodeURIComponent(fname)}`;
                        const isVideo = /\.(webm|mp4|gif)$/i.test(fname);
                        return (
                          <div
                            key={fname}
                            className="overflow-hidden rounded-lg border border-zinc-800 bg-zinc-900"
                          >
                            {isVideo ? (
                              <video
                                src={url}
                                controls
                                loop
                                playsInline
                                className="max-h-64 w-full bg-black object-contain"
                              />
                            ) : (
                              <a href={url} target="_blank" rel="noreferrer">
                                <img
                                  src={url}
                                  alt={job.prompt}
                                  className="max-h-64 w-full bg-black object-contain"
                                />
                              </a>
                            )}
                            <div className="flex items-center justify-between gap-2 px-2.5 py-1.5 text-[11px] text-zinc-400">
                              <span>
                                seed {job.seed} · {job.elapsed_sec.toFixed(1)}s
                              </span>
                              <div className="flex items-center gap-2">
                                {!isVideo && (
                                  <button
                                    onClick={() => void handleSendToImg2Video(job, fname)}
                                    className="text-violet-300 hover:text-violet-200"
                                  >
                                    Img→Video
                                  </button>
                                )}
                                <a
                                  href={url}
                                  download={fname}
                                  className="inline-flex items-center gap-1 text-zinc-200 hover:text-white"
                                >
                                  <Download className="h-3 w-3" />
                                  Save
                                </a>
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
