import { useState } from "react";
import {
  AlertTriangle,
  HardDrive,
  Plus,
  RefreshCw,
  Trash2,
  DownloadCloud,
  Play,
  Wand2,
  Sparkles,
  Loader2,
} from "lucide-react";
import {
  api,
  DriveArtifactRecord,
  DriveQuotaInfo,
  EngineType,
  formatBytes,
  GpuTier,
  HfInspectResult,
  ModelRecord,
  SessionRecord,
  StoragePolicy,
} from "../api";

interface ModelsProps {
  models: ModelRecord[];
  quota: DriveQuotaInfo | null;
  artifacts: DriveArtifactRecord[];
  driveError?: string | null;
  driveLoading?: boolean;
  activePrepSessions?: SessionRecord[];
  onRefresh: () => void;
  onRefreshDrive?: () => void;
  onSelectLogSession: (id: string) => void;
  onOpenMediaStudio?: () => void;
}

export function Models({
  models,
  quota,
  artifacts,
  driveError = null,
  driveLoading = false,
  activePrepSessions = [],
  onRefresh,
  onRefreshDrive,
  onSelectLogSession,
  onOpenMediaStudio,
}: ModelsProps) {
  const [showAdd, setShowAdd] = useState(false);
  const [hfUrlInput, setHfUrlInput] = useState("");
  const [inspecting, setInspecting] = useState(false);
  const [inspected, setInspected] = useState<HfInspectResult | null>(null);
  const [slug, setSlug] = useState("");
  const [name, setName] = useState("");
  const [hfRepo, setHfRepo] = useState("");
  const [engine, setEngine] = useState<EngineType>("llamacpp");
  const [gpu, setGpu] = useState<GpuTier>("L4");
  const [sizeGb, setSizeGb] = useState(20);
  const [minVramGb, setMinVramGb] = useState(24);
  const [storagePolicy, setStoragePolicy] = useState<StoragePolicy>("drive_cached");
  const [description, setDescription] = useState("");
  const [engineConfig, setEngineConfig] = useState<Record<string, unknown>>({});
  const [msg, setMsg] = useState("");
  const [busySlug, setBusySlug] = useState("");

  const usedPct = quota && quota.total_bytes > 0 ? (quota.used_bytes / quota.total_bytes) * 100 : 0;

  const runInspect = async (rawInput: string) => {
    const trimmed = rawInput.trim();
    if (!trimmed) return;
    setInspecting(true);
    setMsg("");
    try {
      const info = await api.inspectHfModel(trimmed);
      setInspected(info);
      setSlug(info.slug);
      setName(info.name);
      setHfRepo(info.hf_repo);
      setEngine(info.engine);
      setGpu(info.recommended_gpu);
      setSizeGb(info.size_gb);
      setMinVramGb(info.min_vram_gb);
      setStoragePolicy(info.storage_policy);
      setDescription(info.description);
      setEngineConfig(info.engine_config || {});
    } catch (err) {
      setMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setInspecting(false);
    }
  };

  const handleAdd = async (e: React.FormEvent) => {
    e.preventDefault();
    setMsg("");
    try {
      await api.addModel({
        slug,
        name,
        hf_repo: hfRepo,
        engine,
        recommended_gpu: gpu,
        size_gb: sizeGb,
        min_vram_gb: minVramGb,
        storage_policy: storagePolicy,
        description,
        engine_config: engineConfig,
      });
      setShowAdd(false);
      setHfUrlInput("");
      setInspected(null);
      setSlug("");
      setName("");
      setHfRepo("");
      setDescription("");
      setEngineConfig({});
      onRefresh();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handlePrep = async (modelSlug: string) => {
    setBusySlug(modelSlug);
    setMsg("");
    try {
      const res = await api.startDrivePrep(modelSlug);
      onSelectLogSession(res.session.id);
      onRefresh();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusySlug("");
    }
  };

  const handleDeleteDrive = async (modelSlug: string) => {
    setBusySlug(modelSlug);
    try {
      await api.deleteDriveArtifact(modelSlug);
      onRefresh();
    } finally {
      setBusySlug("");
    }
  };

  const handleLaunch = async (m: ModelRecord) => {
    setBusySlug(m.slug);
    setMsg("");
    try {
      const res = await api.startSession({
        model_slug: m.slug,
        gpu_tier: m.recommended_gpu,
        context_length: m.default_ctx,
        storage_policy: m.storage_policy,
      });
      onSelectLogSession(res.session.id);
      onRefresh();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusySlug("");
    }
  };

  return (
    <div className="space-y-6">
      {msg && (
        <div className="rounded-lg border border-red-500/40 bg-red-950/40 px-4 py-2.5 text-sm text-red-200">
          {msg}
        </div>
      )}

      {/* 2 TB Google Drive Vault Quota */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <HardDrive
              className={`h-4 w-4 ${driveError ? "text-amber-400" : "text-emerald-400"}`}
            />
            <h2 className="text-sm font-semibold text-zinc-100">
              Google Drive Vault{quota ? ` (${quota.remote}:${quota.root_path})` : ""}
            </h2>
            {quota?.is_mock && (
              <span className="rounded bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-400">
                Simulated 2 TiB
              </span>
            )}
          </div>
          <div className="flex items-center gap-2 text-xs text-zinc-300">
            <span>
              {quota
                ? `${formatBytes(quota.used_bytes)} / ${formatBytes(quota.total_bytes)} used`
                : driveError
                ? "Unavailable"
                : driveLoading
                ? "Checking..."
                : "—"}
            </span>
            {onRefreshDrive && (
              <button
                type="button"
                onClick={onRefreshDrive}
                disabled={driveLoading}
                title="Refresh Google Drive quota and cached models"
                className="inline-flex items-center gap-1 rounded-md border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-[11px] text-zinc-300 hover:border-zinc-500 hover:text-zinc-100 disabled:opacity-50"
              >
                <RefreshCw className={`h-3 w-3 ${driveLoading ? "animate-spin" : ""}`} />
                Refresh
              </button>
            )}
          </div>
        </div>
        <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-zinc-800">
          <div
            className={`h-full transition-all ${driveError ? "bg-amber-500/60" : "bg-emerald-500"}`}
            style={{ width: quota ? `${Math.min(100, Math.max(1, usedPct))}%` : "0%" }}
          />
        </div>
        {driveError && (
          <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
            <span className="break-words font-mono text-[11px] leading-relaxed">{driveError}</span>
          </div>
        )}
        {artifacts.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-2 text-xs">
            {artifacts.map((a) => (
              <span
                key={a.slug}
                className="inline-flex items-center gap-1.5 rounded-md bg-zinc-950 px-2.5 py-1 text-zinc-300 ring-1 ring-zinc-800"
              >
                {a.slug} ({formatBytes(a.size_bytes)})
                <button
                  onClick={() => handleDeleteDrive(a.slug)}
                  className="text-zinc-500 hover:text-red-400"
                  title="Delete from Drive"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              </span>
            ))}
          </div>
        )}
      </section>

      {/* Catalog Header */}
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-zinc-400">
          Model Catalog ({models.length})
        </h2>
        <button
          onClick={() => setShowAdd(!showAdd)}
          className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-100 px-3 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-white"
        >
          <Plus className="h-3.5 w-3.5" />
          Add Hugging Face Model
        </button>
      </div>

      {showAdd && (
        <form
          onSubmit={handleAdd}
          className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/80 p-4"
        >
          <div className="flex flex-wrap gap-2">
            <input
              placeholder="Paste Hugging Face URL or owner/repo (auto-fills below)..."
              value={hfUrlInput}
              onChange={(e) => setHfUrlInput(e.target.value)}
              onPaste={(e) => {
                const pasted = e.clipboardData.getData("text").trim();
                if (pasted.includes("huggingface.co/") || pasted.includes("hf.co/")) {
                  setHfUrlInput(pasted);
                  void runInspect(pasted);
                }
              }}
              className="min-w-[260px] flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100"
            />
            <button
              type="button"
              onClick={() => void runInspect(hfUrlInput)}
              disabled={inspecting || !hfUrlInput.trim()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-violet-500 px-3 py-2 text-xs font-semibold text-white hover:bg-violet-400 disabled:opacity-50"
            >
              <Wand2 className="h-3.5 w-3.5" />
              {inspecting ? "Inspecting..." : "Auto-Fill"}
            </button>
          </div>

          {inspected?.is_lora && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-violet-500/40 bg-violet-950/30 px-3 py-2 text-xs text-violet-200">
              <span>
                Detected a <strong>LoRA adapter</strong>
                {inspected.base_model ? ` for ${inspected.base_model}` : ""} (
                <span className="font-mono">{inspected.selected_file || ".safetensors"}</span>,{" "}
                {inspected.size_gb} GiB). Attach it directly under{" "}
                <strong>LoRA Adapter</strong> in Image &amp; Video Studio instead of launching as a
                standalone model.
              </span>
              {onOpenMediaStudio && (
                <button
                  type="button"
                  onClick={onOpenMediaStudio}
                  className="inline-flex items-center gap-1 rounded-lg bg-violet-500 px-2.5 py-1 text-xs font-semibold text-white hover:bg-violet-400"
                >
                  <Sparkles className="h-3 w-3" />
                  Open Studio →
                </button>
              )}
            </div>
          )}

          <div className="grid gap-3 sm:grid-cols-3">
            <input
              required
              placeholder="slug (e.g. qwen3-14b-q4km)"
              value={slug}
              onChange={(e) => setSlug(e.target.value)}
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100"
            />
            <input
              required
              placeholder="Display Name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100"
            />
            <input
              required
              placeholder="HF Repo (org/model)"
              value={hfRepo}
              onChange={(e) => setHfRepo(e.target.value)}
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100"
            />
            <select
              value={engine}
              onChange={(e) => setEngine(e.target.value as EngineType)}
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100"
            >
              <option value="llamacpp">llama.cpp (GGUF)</option>
              <option value="maya">Project Maya (EXL3 / IK2)</option>
              <option value="vllm">vLLM</option>
              <option value="comfyui">ComfyUI (Image / Video)</option>
            </select>
            <select
              value={gpu}
              onChange={(e) => setGpu(e.target.value as GpuTier)}
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100"
            >
              <option value="L4">L4 (24GB)</option>
              <option value="G4">G4 (96GB)</option>
              <option value="A100">A100 (40GB)</option>
              <option value="T4">T4 (16GB)</option>
            </select>
            <div className="flex gap-2">
              <input
                type="number"
                step="0.1"
                value={sizeGb}
                onChange={(e) => setSizeGb(Number(e.target.value))}
                title="Estimated size (GiB)"
                className="w-24 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100"
              />
              <button
                type="submit"
                className="flex-1 rounded-lg bg-emerald-500 px-3 py-2 text-xs font-semibold text-zinc-950 hover:bg-emerald-400"
              >
                Save Model
              </button>
            </div>
          </div>

          <input
            placeholder="Description (auto-filled from Hugging Face)"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-300"
          />
        </form>
      )}

      {/* Model Grid */}
      <div className="grid gap-4 md:grid-cols-2">
        {models.map((m) => {
          const activePrep = activePrepSessions.find((p) => p.model_slug === m.slug);
          const prepPctMatch = activePrep?.status_detail?.match(/(\d+(?:\.\d+)?)%/);
          const prepPct = prepPctMatch ? Math.min(100, Math.max(3, Number(prepPctMatch[1]))) : null;

          return (
          <div
            key={m.slug}
            className="flex flex-col justify-between rounded-xl border border-zinc-800 bg-zinc-900/60 p-4"
          >
            <div>
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-zinc-100">{m.name}</h3>
                  <p className="font-mono text-[11px] text-zinc-400">{m.hf_repo}</p>
                </div>
                {activePrep ? (
                  <button
                    type="button"
                    onClick={() => onSelectLogSession(activePrep.id)}
                    className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2 py-0.5 text-[11px] font-medium text-amber-300 ring-1 ring-amber-500/30 hover:bg-amber-500/25"
                  >
                    <Loader2 className="h-3 w-3 animate-spin" />
                    Caching ({activePrep.status})
                  </button>
                ) : (
                  <span
                    className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                      m.drive_cached
                        ? "bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30"
                        : "bg-zinc-800 text-zinc-400"
                    }`}
                  >
                    {m.drive_cached ? "Cached in Drive" : "Not Cached"}
                  </span>
                )}
              </div>
              <p className="mt-2 text-xs text-zinc-400">{m.description}</p>
              {activePrep && (
                <div className="mt-2.5 space-y-1 rounded-lg bg-zinc-950/80 p-2 text-[11px] ring-1 ring-zinc-800">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-emerald-300">
                      {activePrep.status_detail || "Preparing CPU Drive cache..."}
                    </span>
                    <button
                      type="button"
                      onClick={() => onSelectLogSession(activePrep.id)}
                      className="shrink-0 text-zinc-400 underline hover:text-zinc-200"
                    >
                      Logs
                    </button>
                  </div>
                  {prepPct !== null && (
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                      <div
                        className="h-full rounded-full bg-emerald-400 transition-all duration-500"
                        style={{ width: `${prepPct}%` }}
                      />
                    </div>
                  )}
                </div>
              )}
              <div className="mt-3 flex flex-wrap gap-1.5 text-[11px] text-zinc-300">
                <span
                  className={`rounded px-2 py-0.5 ${
                    m.engine === "comfyui"
                      ? "bg-violet-500/20 text-violet-300 ring-1 ring-violet-500/30"
                      : "bg-zinc-800"
                  }`}
                >
                  {m.engine}
                </span>
                <span className="rounded bg-zinc-800 px-2 py-0.5">{m.recommended_gpu}</span>
                <span className="rounded bg-zinc-800 px-2 py-0.5">{m.size_gb} GiB</span>
                {m.engine !== "comfyui" && (
                  <span className="rounded bg-zinc-800 px-2 py-0.5">
                    ctx {m.default_ctx.toLocaleString()}
                  </span>
                )}
              </div>
            </div>

            <div className="mt-4 flex flex-wrap gap-2 border-t border-zinc-800/80 pt-3">
              <button
                onClick={() => handleLaunch(m)}
                disabled={busySlug === m.slug}
                className={`inline-flex items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold ${
                  m.engine === "comfyui"
                    ? "bg-violet-500 text-white hover:bg-violet-400"
                    : "bg-emerald-500 text-zinc-950 hover:bg-emerald-400"
                }`}
              >
                <Play className="h-3 w-3" />
                Launch GPU
              </button>
              <button
                onClick={() => handlePrep(m.slug)}
                disabled={busySlug === m.slug || Boolean(activePrep)}
                className="inline-flex items-center gap-1 rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-700 disabled:opacity-50"
              >
                <DownloadCloud className="h-3.5 w-3.5" />
                {activePrep ? "Caching..." : "Cache to Drive (CPU)"}
              </button>
              {!m.is_builtin && (
                <button
                  onClick={() => api.deleteModel(m.slug).then(onRefresh)}
                  className="ml-auto rounded-lg p-1.5 text-zinc-500 hover:text-red-400"
                  title="Remove custom model"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          </div>
          );
        })}
      </div>
    </div>
  );
}
