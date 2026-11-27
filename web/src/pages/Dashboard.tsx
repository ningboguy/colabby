import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Play,
  Square,
  HardDriveDownload,
  ShieldCheck,
  Flame,
  Clock,
  Sparkles,
  TrendingDown,
  Zap,
} from "lucide-react";
import {
  api,
  CuSnapshotRecord,
  GpuTier,
  LifecycleMode,
  ModelRecord,
  RuntimeMetrics,
  SessionRecord,
  StoragePolicy,
  SystemStatus,
} from "../api";

interface DashboardProps {
  status: SystemStatus | null;
  models: ModelRecord[];
  sessions: SessionRecord[];
  onRefresh: () => void;
  onSelectLogSession: (id: string) => void;
  onOpenMediaStudio?: () => void;
}

const TIER_VRAM_GB: Record<GpuTier, number> = {
  CPU: 0,
  T4: 16,
  L4: 24,
  A100: 40,
  G4: 96,
};

export function Dashboard({
  status,
  models,
  sessions,
  onRefresh,
  onSelectLogSession,
  onOpenMediaStudio,
}: DashboardProps) {
  const active = status?.active_gpu_session ?? status?.active_llm_session ?? null;

  const llmModels = models.filter((m) => m.engine !== "comfyui");
  const mediaModels = models.filter((m) => m.engine === "comfyui");

  const [selectedSlug, setSelectedSlug] = useState<string>(
    llmModels[0]?.slug || "glm-5.3-flash-2.51bpw"
  );
  const selectedModel = llmModels.find((m) => m.slug === selectedSlug) || llmModels[0];

  const [gpuTier, setGpuTier] = useState<GpuTier>(selectedModel?.recommended_gpu || "G4");
  const [ctxLen, setCtxLen] = useState<number>(selectedModel?.default_ctx || 131072);
  const [storagePolicy, setStoragePolicy] = useState<StoragePolicy>(
    selectedModel?.storage_policy || "drive_cached"
  );
  const [lifecycleMode, setLifecycleMode] = useState<LifecycleMode>("idle_auto_stop");
  const [idleMin, setIdleMin] = useState<number>(30);
  const [maxMin, setMaxMin] = useState<number>(180);
  const [cuCap, setCuCap] = useState<number>(25);

  const [mediaSlug, setMediaSlug] = useState<string>("flux1-schnell-fp8");
  const selectedMediaModel =
    mediaModels.find((m) => m.slug === mediaSlug) || mediaModels[0];
  const [mediaGpuTier, setMediaGpuTier] = useState<GpuTier>(
    selectedMediaModel?.recommended_gpu || "L4"
  );
  const [mediaStoragePolicy, setMediaStoragePolicy] = useState<StoragePolicy>(
    selectedMediaModel?.storage_policy || "ephemeral_hf"
  );
  const [mediaSynced, setMediaSynced] = useState(false);
  const [mediaRunOnce, setMediaRunOnce] = useState<boolean>(true);
  const [mediaIdleMin, setMediaIdleMin] = useState<number>(15);
  const [mediaMaxMin, setMediaMaxMin] = useState<number>(180);
  const [mediaCuCap, setMediaCuCap] = useState<number>(25);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [metrics, setMetrics] = useState<RuntimeMetrics | null>(null);
  const [cuSnapshots, setCuSnapshots] = useState<CuSnapshotRecord[]>([]);
  const [defaultsSynced, setDefaultsSynced] = useState(false);

  useEffect(() => {
    if (defaultsSynced || !status?.defaults) return;
    setIdleMin(status.defaults.idle_timeout_min);
    setMaxMin(status.defaults.max_duration_min);
    setCuCap(status.defaults.cu_budget_cap);
    setMediaMaxMin(status.defaults.max_duration_min);
    setMediaCuCap(status.defaults.cu_budget_cap);
    setDefaultsSynced(true);
  }, [defaultsSynced, status?.defaults]);

  useEffect(() => {
    let cancelled = false;
    void api
      .getCuHistory(24)
      .then((res) => {
        if (!cancelled) setCuSnapshots(res.snapshots);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [sessions.length, active?.status]);

  useEffect(() => {
    if (!active || active.status !== "running") {
      setMetrics(null);
      return;
    }
    let cancelled = false;
    const poll = async () => {
      try {
        const res = await api.getRuntimeMetrics();
        if (!cancelled) setMetrics(res.available ? res.metrics : null);
      } catch {
        // ignore transient metric poll errors
      }
    };
    void poll();
    const timer = setInterval(() => void poll(), 5000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [active?.id, active?.status]);

  useEffect(() => {
    if (mediaSynced) return;
    const found =
      models.find((m) => m.engine === "comfyui" && m.slug === mediaSlug) ||
      models.find((m) => m.engine === "comfyui");
    if (found) {
      setMediaSlug(found.slug);
      setMediaGpuTier(found.recommended_gpu);
      setMediaStoragePolicy(found.storage_policy);
      setMediaSynced(true);
    }
  }, [models, mediaSlug, mediaSynced]);

  const handleModelChange = (slug: string) => {
    setSelectedSlug(slug);
    const m = llmModels.find((x) => x.slug === slug);
    if (m) {
      setGpuTier(m.recommended_gpu);
      setCtxLen(m.default_ctx);
      setStoragePolicy(m.storage_policy);
    }
  };

  const handleMediaModelChange = (slug: string) => {
    setMediaSlug(slug);
    const m = mediaModels.find((x) => x.slug === slug);
    if (m) {
      setMediaGpuTier(m.recommended_gpu);
      setMediaStoragePolicy(m.storage_policy);
    }
  };

  const handleLaunchMedia = async () => {
    setBusy(true);
    setError("");
    try {
      const res = await api.startSession({
        model_slug: mediaSlug,
        gpu_tier: mediaGpuTier,
        storage_policy: mediaStoragePolicy,
        lifecycle_mode: mediaRunOnce ? "run_once" : "idle_auto_stop",
        idle_timeout_min: mediaIdleMin,
        max_duration_min: mediaMaxMin,
        cu_budget_cap: mediaCuCap,
        save_to_drive: mediaStoragePolicy === "drive_cached",
      });
      onSelectLogSession(res.session.id);
      onRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleLaunch = async () => {
    setBusy(true);
    setError("");
    try {
      const res = await api.startSession({
        model_slug: selectedSlug,
        gpu_tier: gpuTier,
        context_length: ctxLen,
        storage_policy: storagePolicy,
        lifecycle_mode: lifecycleMode,
        idle_timeout_min: idleMin,
        max_duration_min: maxMin,
        cu_budget_cap: cuCap,
        save_to_drive: storagePolicy === "drive_cached",
      });
      onSelectLogSession(res.session.id);
      onRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const toggleLifecycle = async (mode: LifecycleMode) => {
    if (!active) return;
    setBusy(true);
    setError("");
    try {
      await api.updateLifecycle(active.id, { lifecycle_mode: mode });
      onRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleStopActive = async () => {
    if (!active) return;
    setBusy(true);
    try {
      await api.stopSession(active.id);
      onRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleSaveToDrive = async () => {
    if (!active) return;
    setBusy(true);
    try {
      await api.saveSessionToDrive(active.id);
      onRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleToggleAutoStart = async () => {
    setBusy(true);
    setError("");
    try {
      await api.updateSystemSettings({
        auto_start_on_request: !status?.auto_start_on_request,
      });
      onRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const lowBalance =
    status !== null &&
    ((status.mode === "real" && status.cu_balance < 20) ||
      (status.cu_balance > 0 && status.cu_balance < 15));

  return (
    <div className="space-y-6">
      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-950/40 px-4 py-3 text-sm text-red-200">
          {error}
        </div>
      )}

      {lowBalance && status && (
        <div className="flex items-center gap-2.5 rounded-lg border border-amber-500/40 bg-amber-950/40 px-4 py-3 text-xs text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
          <span>
            Low Compute Unit balance: <strong>{status.cu_balance.toFixed(2)} CU</strong> remaining.
            Lower your CU Cap or keep <strong>Idle Auto-Stop</strong> active to avoid interruptions.
          </span>
        </div>
      )}

      {/* Active Session Card */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-zinc-400">
            Active GPU Runtime
          </h2>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void handleToggleAutoStart()}
              disabled={busy}
              title="Automatically boot the requested catalog model when /v1/chat/completions or /v1/messages is called while idle"
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 transition ${
                status?.auto_start_on_request
                  ? "bg-sky-500/20 text-sky-300 ring-sky-500/40 hover:bg-sky-500/30"
                  : "bg-zinc-800/80 text-zinc-400 ring-zinc-700 hover:text-zinc-200"
              }`}
            >
              <Zap className="h-3 w-3" />
              Auto-Boot on /v1: {status?.auto_start_on_request ? "ON" : "OFF"}
            </button>
            {active ? (
              <span
                className={`rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ${
                  active.engine === "comfyui"
                    ? "bg-violet-500/15 text-violet-300 ring-violet-500/30"
                    : "bg-emerald-500/15 text-emerald-300 ring-emerald-500/30"
                }`}
              >
                {active.engine === "comfyui" ? `comfyui · ${active.status}` : active.status}
              </span>
            ) : (
              <span className="rounded-full bg-zinc-800 px-2.5 py-0.5 text-xs text-zinc-400">
                Stopped
              </span>
            )}
          </div>
        </div>

          {active ? (
            <div className="space-y-4">
              <div className="rounded-lg bg-zinc-950/70 p-4 ring-1 ring-zinc-800">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="text-base font-semibold text-zinc-100">{active.model_slug}</div>
                    <div className="text-xs text-zinc-400">
                      {active.actual_gpu || active.gpu_tier} · {active.engine} · ctx{" "}
                      {active.context_length.toLocaleString()}
                    </div>
                  </div>
                  <div className="text-right text-xs">
                    <div className="font-mono text-amber-300">
                      ~{active.cu_rate_hourly.toFixed(2)} CU/hr
                    </div>
                    <div className="text-zinc-400">
                      Spent est: {active.cu_spent_est.toFixed(3)} / {active.cu_budget_cap} CU
                    </div>
                  </div>
                </div>
                <div className="mt-3 flex flex-wrap gap-2 text-xs text-zinc-300">
                  <span className="rounded bg-zinc-800 px-2 py-0.5">
                    Gateway: {status?.gateway_url}
                  </span>
                  <span className="rounded bg-zinc-800 px-2 py-0.5">
                    Tunnel: {active.tunnel_healthy ? "200 OK" : "connecting"}
                  </span>
                  <span className="rounded bg-zinc-800 px-2 py-0.5">
                    Requests: {active.request_count}
                  </span>
                </div>
                {active.status_detail && (
                  <div className="mt-3 space-y-1.5 text-xs">
                    <div className="font-mono text-emerald-300">{active.status_detail}</div>
                    {active.status !== "running" &&
                      (() => {
                        const pctMatch = active.status_detail.match(/(\d+(?:\.\d+)?)%/);
                        if (!pctMatch) return null;
                        const pct = Math.min(100, Math.max(0, Number(pctMatch[1])));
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

                {/* Colab Notebook-style compact live resource monitor */}
                {active.status === "running" && metrics && (
                  <div className="mt-3.5 border-t border-zinc-800/80 pt-3">
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-zinc-400">
                      <span className="inline-flex items-center gap-1.5 font-medium text-zinc-300">
                        <Activity className="h-3.5 w-3.5 text-emerald-400" />
                        Runtime Resources
                      </span>
                      <span className="font-mono text-zinc-400">
                        {metrics.gpu_name || active.actual_gpu || active.gpu_tier}
                        {typeof metrics.gpu_util_pct === "number"
                          ? ` · GPU ${Math.round(metrics.gpu_util_pct)}%`
                          : ""}
                        {typeof metrics.gpu_temp_c === "number"
                          ? ` · ${metrics.gpu_temp_c}°C`
                          : ""}
                      </span>
                    </div>
                    <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
                      {(() => {
                        const toGb = (b?: number) => ((b ?? 0) / 1024 ** 3).toFixed(1);
                        const barColor = (pct: number) =>
                          pct >= 88
                            ? "bg-red-400"
                            : pct >= 70
                            ? "bg-amber-400"
                            : "bg-emerald-400";

                        const ramPct =
                          metrics.ram_total_bytes && metrics.ram_total_bytes > 0
                            ? Math.min(
                                100,
                                ((metrics.ram_used_bytes ?? 0) / metrics.ram_total_bytes) * 100
                              )
                            : 0;
                        const vramPct =
                          metrics.vram_total_bytes && metrics.vram_total_bytes > 0
                            ? Math.min(
                                100,
                                ((metrics.vram_used_bytes ?? 0) / metrics.vram_total_bytes) * 100
                              )
                            : 0;
                        const diskPct =
                          metrics.disk_total_bytes && metrics.disk_total_bytes > 0
                            ? Math.min(
                                100,
                                ((metrics.disk_used_bytes ?? 0) / metrics.disk_total_bytes) * 100
                              )
                            : 0;
                        const cpuPct = Math.min(100, Math.max(0, metrics.cpu_pct ?? 0));

                        const meters = [
                          {
                            label: "System RAM",
                            value: metrics.ram_total_bytes
                              ? `${toGb(metrics.ram_used_bytes)} / ${toGb(metrics.ram_total_bytes)} GB`
                              : "—",
                            pct: ramPct,
                          },
                          {
                            label: "GPU RAM",
                            value: metrics.vram_total_bytes
                              ? `${toGb(metrics.vram_used_bytes)} / ${toGb(metrics.vram_total_bytes)} GB`
                              : "—",
                            pct: vramPct,
                          },
                          {
                            label: "Disk",
                            value: metrics.disk_total_bytes
                              ? `${toGb(metrics.disk_used_bytes)} / ${toGb(metrics.disk_total_bytes)} GB`
                              : "—",
                            pct: diskPct,
                          },
                          {
                            label: "CPU",
                            value:
                              typeof metrics.cpu_pct === "number"
                                ? `${metrics.cpu_pct.toFixed(0)}%${
                                    metrics.cpu_cores ? ` (${metrics.cpu_cores}c)` : ""
                                  }`
                                : "—",
                            pct: cpuPct,
                          },
                        ];

                        return meters.map((m) => (
                          <div
                            key={m.label}
                            className="rounded-md bg-zinc-900/80 px-2.5 py-2 ring-1 ring-zinc-800/80"
                          >
                            <div className="mb-1 flex items-center justify-between text-[11px]">
                              <span className="text-zinc-400">{m.label}</span>
                              <span className="font-mono text-zinc-200">{m.value}</span>
                            </div>
                            <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                              <div
                                className={`h-full rounded-full transition-all duration-500 ${barColor(m.pct)}`}
                                style={{ width: `${Math.max(2, m.pct)}%` }}
                              />
                            </div>
                          </div>
                        ));
                      })()}
                    </div>
                  </div>
                )}
              </div>

              {/* Keep Running vs Idle Auto-Stop Controls */}
              <div className="rounded-lg border border-zinc-800 bg-zinc-950/40 p-3.5">
                <div className="mb-2 flex items-center justify-between text-xs font-medium text-zinc-300">
                  <span className="flex items-center gap-1.5">
                    <Clock className="h-3.5 w-3.5 text-zinc-400" />
                    Keep Running / Auto-Off Policy
                  </span>
                  <span className="text-zinc-400">
                    Idle: {active.idle_timeout_min}m · Max: {active.max_duration_min}m
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    onClick={() => toggleLifecycle("idle_auto_stop")}
                    disabled={busy}
                    className={`flex items-center justify-center gap-1.5 rounded-lg px-3 py-2 text-xs font-medium transition ${
                      active.lifecycle_mode === "idle_auto_stop"
                        ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                        : "bg-zinc-900 text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    <ShieldCheck className="h-3.5 w-3.5" />
                    Idle Auto-Stop ({active.idle_timeout_min}m)
                  </button>
                  <button
                    onClick={() => toggleLifecycle("keep_running")}
                    disabled={busy}
                    className={`flex items-center justify-center gap-1.5 rounded-lg px-3 py-2 text-xs font-medium transition ${
                      active.lifecycle_mode === "keep_running"
                        ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40"
                        : "bg-zinc-900 text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    <Flame className="h-3.5 w-3.5" />
                    Keep Running (Pinned)
                  </button>
                </div>
              </div>

              <div className="flex flex-wrap gap-2">
                {active.engine === "comfyui" && onOpenMediaStudio && (
                  <button
                    onClick={onOpenMediaStudio}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-violet-500 px-3 py-2 text-xs font-semibold text-white hover:bg-violet-400"
                  >
                    <Sparkles className="h-3.5 w-3.5" />
                    Open Image/Video Studio
                  </button>
                )}
                {active.storage_policy === "ephemeral_hf" && (
                  <button
                    onClick={handleSaveToDrive}
                    disabled={busy}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-2 text-xs font-medium text-zinc-100 hover:bg-zinc-700"
                  >
                    <HardDriveDownload className="h-3.5 w-3.5" />
                    Save Weights to Drive
                  </button>
                )}
                <button
                  onClick={() => onSelectLogSession(active.id)}
                  className="rounded-lg bg-zinc-800 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-700"
                >
                  View Live Logs
                </button>
                <button
                  onClick={handleStopActive}
                  disabled={busy}
                  className="ml-auto inline-flex items-center gap-1.5 rounded-lg bg-red-600/80 px-3.5 py-2 text-xs font-semibold text-white hover:bg-red-500"
                >
                  <Square className="h-3.5 w-3.5" />
                  Turn Off GPU
                </button>
              </div>
            </div>
          ) : (
            <div className="flex h-32 flex-col items-center justify-center rounded-lg border border-dashed border-zinc-800 text-center">
              <p className="text-sm font-medium text-zinc-300">No Colab GPU running</p>
              <p className="mt-1 max-w-md text-xs text-zinc-500">
                Compute Unit burn is 0.00 CU/hr. Pick a Text LLM or Image/Video ComfyUI preset below
                to boot a runtime on demand.
              </p>
            </div>
          )}
      </section>

      <div className="grid gap-6 lg:grid-cols-2">
        {/* Left: Text LLM Launch Card */}
        <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-5">
          <h2 className="mb-4 text-sm font-semibold uppercase tracking-wider text-zinc-400">
            Launch Text LLM on Colab
          </h2>
          <div className="space-y-3">
            <div>
              <label className="mb-1 block text-xs text-zinc-400">Model</label>
              <select
                value={selectedSlug}
                onChange={(e) => handleModelChange(e.target.value)}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100"
              >
                {llmModels.map((m) => (
                  <option key={m.slug} value={m.slug}>
                    {m.name} [{m.engine} · {m.recommended_gpu}]{" "}
                    {m.drive_cached ? "· Cached in Drive" : ""}
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-xs text-zinc-400">GPU Tier</label>
                <select
                  value={gpuTier}
                  onChange={(e) => setGpuTier(e.target.value as GpuTier)}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100"
                >
                  <option value="G4">G4 (RTX PRO 6000 96GB)</option>
                  <option value="L4">L4 (24GB)</option>
                  <option value="A100">A100 (40GB)</option>
                  <option value="T4">T4 (16GB)</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs text-zinc-400">Context Length</label>
                <input
                  type="number"
                  value={ctxLen}
                  onChange={(e) => setCtxLen(Number(e.target.value))}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100"
                />
              </div>
            </div>

            {selectedModel && TIER_VRAM_GB[gpuTier] < selectedModel.min_vram_gb && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-500/40 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
                <span>
                  <strong>{selectedModel.name}</strong> ({selectedModel.size_gb} GiB) needs ~
                  {selectedModel.min_vram_gb} GB VRAM, exceeding {gpuTier} (
                  {TIER_VRAM_GB[gpuTier]} GB). Layers will offload to slow CPU RAM.
                </span>
                <button
                  type="button"
                  onClick={() => setGpuTier(selectedModel.recommended_gpu)}
                  className="rounded bg-amber-500/25 px-2 py-1 font-semibold text-amber-100 hover:bg-amber-500/40"
                >
                  Use {selectedModel.recommended_gpu} ({TIER_VRAM_GB[selectedModel.recommended_gpu]}GB)
                </button>
              </div>
            )}

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-xs text-zinc-400">Weight Storage</label>
                <select
                  value={storagePolicy}
                  onChange={(e) => setStoragePolicy(e.target.value as StoragePolicy)}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100"
                >
                  <option value="drive_cached">Drive Vault Cache (2 TB)</option>
                  <option value="ephemeral_hf">Ephemeral HF (No Drive)</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs text-zinc-400">Run Policy</label>
                <select
                  value={lifecycleMode}
                  onChange={(e) => setLifecycleMode(e.target.value as LifecycleMode)}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100"
                >
                  <option value="idle_auto_stop">Idle Auto-Stop</option>
                  <option value="keep_running">Keep Running (Until Stop)</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="mb-1 block text-xs text-zinc-400">Idle Off (min)</label>
                <input
                  type="number"
                  value={idleMin}
                  onChange={(e) => setIdleMin(Number(e.target.value))}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-sm text-zinc-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-zinc-400">Max Run (min)</label>
                <input
                  type="number"
                  value={maxMin}
                  onChange={(e) => setMaxMin(Number(e.target.value))}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-sm text-zinc-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-zinc-400">CU Cap</label>
                <input
                  type="number"
                  step="0.5"
                  value={cuCap}
                  onChange={(e) => setCuCap(Number(e.target.value))}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-sm text-zinc-100"
                />
              </div>
            </div>

            <button
              onClick={handleLaunch}
              disabled={busy || Boolean(active)}
              className="mt-2 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-zinc-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {active ? "Stop Active GPU First" : "Start GPU Runtime"}
            </button>
          </div>
        </section>

        {/* Right: Image / Video ComfyUI Launch Card */}
        <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-5">
          <div className="mb-4 flex items-center justify-between gap-2">
            <h2 className="flex items-center gap-1.5 text-sm font-semibold uppercase tracking-wider text-zinc-400">
              <Sparkles className="h-4 w-4 text-violet-400" />
              Launch Image / Video (ComfyUI)
            </h2>
            {onOpenMediaStudio && (
              <button
                onClick={onOpenMediaStudio}
                className="text-xs font-medium text-violet-300 hover:text-violet-200"
              >
                Open Studio →
              </button>
            )}
          </div>
          <div className="space-y-3">
            <div>
              <label className="mb-1 block text-xs text-zinc-400">Model Preset</label>
              <select
                value={mediaSlug}
                onChange={(e) => handleMediaModelChange(e.target.value)}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100"
              >
                {mediaModels.map((m) => (
                  <option key={m.slug} value={m.slug}>
                    {m.name} [{m.recommended_gpu}] {m.drive_cached ? "· Cached in Drive" : ""}
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-xs text-zinc-400">GPU Tier</label>
                <select
                  value={mediaGpuTier}
                  onChange={(e) => setMediaGpuTier(e.target.value as GpuTier)}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100"
                >
                  <option value="T4">T4 (16GB)</option>
                  <option value="L4">L4 (24GB)</option>
                  <option value="A100">A100 (40GB)</option>
                  <option value="G4">G4 (RTX PRO 6000 96GB)</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs text-zinc-400">Weight Storage</label>
                <select
                  value={mediaStoragePolicy}
                  onChange={(e) => setMediaStoragePolicy(e.target.value as StoragePolicy)}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100"
                >
                  <option value="drive_cached">Drive Vault Cache (2 TB)</option>
                  <option value="ephemeral_hf">Ephemeral HF (No Drive)</option>
                </select>
              </div>
            </div>

            <label className="flex cursor-pointer items-start gap-2.5 rounded-lg border border-zinc-800 bg-zinc-950/60 p-2.5 text-xs">
              <input
                type="checkbox"
                checked={mediaRunOnce}
                onChange={(e) => setMediaRunOnce(e.target.checked)}
                className="mt-0.5 h-4 w-4 rounded border-zinc-600 accent-violet-500"
              />
              <span className="text-zinc-300">
                Auto-stop GPU after job finishes (Run Once — uncheck to keep warm for next job)
              </span>
            </label>

            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="mb-1 block text-xs text-zinc-400">Idle Off (min)</label>
                <input
                  type="number"
                  value={mediaIdleMin}
                  onChange={(e) => setMediaIdleMin(Number(e.target.value))}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-sm text-zinc-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-zinc-400">Max Run (min)</label>
                <input
                  type="number"
                  value={mediaMaxMin}
                  onChange={(e) => setMediaMaxMin(Number(e.target.value))}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-sm text-zinc-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-zinc-400">CU Cap</label>
                <input
                  type="number"
                  step="0.5"
                  value={mediaCuCap}
                  onChange={(e) => setMediaCuCap(Number(e.target.value))}
                  className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-sm text-zinc-100"
                />
              </div>
            </div>

            <button
              onClick={handleLaunchMedia}
              disabled={busy || Boolean(active) || mediaModels.length === 0}
              className="mt-2 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-violet-500 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-violet-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Sparkles className="h-4 w-4" />
              {active ? "Stop Active GPU First" : "Start ComfyUI Runtime"}
            </button>
          </div>
        </section>
      </div>

      {/* Compute Unit Telemetry & History */}
      {cuSnapshots.length > 0 && (
        <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-1.5 text-sm font-semibold uppercase tracking-wider text-zinc-400">
              <TrendingDown className="h-4 w-4 text-emerald-400" />
              Compute Unit History ({cuSnapshots.length} snapshots)
            </h2>
            <span className="font-mono text-xs text-zinc-400">
              Latest: {cuSnapshots[0].balance.toFixed(2)} CU · {cuSnapshots[0].rate_hourly.toFixed(2)} CU/hr
            </span>
          </div>

          {cuSnapshots.length >= 2 && (
            <div className="mb-3 rounded-lg bg-zinc-950/80 p-3 ring-1 ring-zinc-800/80">
              {(() => {
                const chron = [...cuSnapshots].reverse();
                const vals = chron.map((c) => c.balance);
                const minV = Math.min(...vals);
                const maxV = Math.max(...vals);
                const span = Math.max(0.5, maxV - minV);
                const w = 600;
                const h = 54;
                const pts = chron
                  .map((c, idx) => {
                    const x = (idx / Math.max(1, chron.length - 1)) * w;
                    const y = h - 6 - ((c.balance - minV) / span) * (h - 12);
                    return `${x.toFixed(1)},${y.toFixed(1)}`;
                  })
                  .join(" ");
                return (
                  <svg
                    viewBox={`0 0 ${w} ${h}`}
                    className="h-14 w-full overflow-visible"
                    aria-label="Compute Unit balance trend"
                  >
                    <polyline
                      fill="none"
                      stroke="rgb(52 211 153)"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      points={pts}
                    />
                  </svg>
                );
              })()}
            </div>
          )}

          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {cuSnapshots.slice(0, 6).map((snap) => (
              <div
                key={snap.id}
                className="flex items-center justify-between gap-2 rounded-lg bg-zinc-950/60 px-3 py-2 text-xs ring-1 ring-zinc-800/80"
              >
                <div className="min-w-0">
                  <div className="truncate font-medium text-zinc-200">
                    {snap.note || "Snapshot"}
                  </div>
                  <div className="text-[11px] text-zinc-500">
                    {new Date(snap.created_at).toLocaleTimeString()}
                  </div>
                </div>
                <div className="shrink-0 text-right font-mono">
                  <div className="text-zinc-200">{snap.balance.toFixed(2)} CU</div>
                  <div className={snap.rate_hourly > 0 ? "text-amber-300" : "text-emerald-400"}>
                    {snap.rate_hourly.toFixed(2)}/hr
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Recent Sessions Table */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-5">
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wider text-zinc-400">
          Recent Sessions
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-zinc-800 text-zinc-400">
              <tr>
                <th className="py-2 pr-3">ID</th>
                <th className="py-2 pr-3">Kind</th>
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 pr-3">Tier</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2 pr-3">CU Est</th>
                <th className="py-2">Detail</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/60">
              {sessions.slice(0, 10).map((s) => (
                <tr
                  key={s.id}
                  onClick={() => onSelectLogSession(s.id)}
                  className="cursor-pointer hover:bg-zinc-800/40"
                >
                  <td className="py-2 pr-3 font-mono text-zinc-300">{s.id}</td>
                  <td className="py-2 pr-3 uppercase text-zinc-400">{s.kind}</td>
                  <td className="py-2 pr-3 font-medium text-zinc-200">{s.model_slug}</td>
                  <td className="py-2 pr-3 text-zinc-300">{s.gpu_tier}</td>
                  <td className="py-2 pr-3 text-zinc-200">{s.status}</td>
                  <td className="py-2 pr-3 font-mono text-zinc-300">{s.cu_spent_est.toFixed(3)}</td>
                  <td className="py-2 text-zinc-400">{s.status_detail}</td>
                </tr>
              ))}
              {sessions.length === 0 && (
                <tr>
                  <td colSpan={7} className="py-6 text-center text-zinc-500">
                    No sessions recorded yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
