export type EngineType = "maya" | "llamacpp" | "vllm" | "comfyui";
export type GpuTier = "CPU" | "T4" | "L4" | "A100" | "G4";
export type StoragePolicy = "drive_cached" | "ephemeral_hf";
export type LifecycleMode = "idle_auto_stop" | "keep_running" | "run_once";
export type MediaKind = "image" | "video";
export type MediaJobStatus =
  | "queued"
  | "booting_gpu"
  | "running"
  | "completed"
  | "failed"
  | "cancelled";

export interface ModelRecord {
  slug: string;
  name: string;
  hf_repo: string;
  engine: EngineType;
  recommended_gpu: GpuTier;
  size_gb: number;
  min_vram_gb: number;
  default_ctx: number;
  max_ctx: number;
  storage_policy: StoragePolicy;
  description: string;
  is_builtin: boolean;
  drive_cached: boolean;
  drive_size_bytes: number;
  drive_status: string;
}

export interface SessionRecord {
  id: string;
  colab_session_name: string;
  kind: "llm" | "prep" | "media";
  model_slug: string;
  engine: EngineType;
  gpu_tier: GpuTier;
  actual_gpu: string;
  context_length: number;
  storage_policy: StoragePolicy;
  lifecycle_mode: LifecycleMode;
  idle_timeout_min: number;
  max_duration_min: number;
  cu_budget_cap: number;
  status: string;
  status_detail: string;
  local_port: number;
  remote_port: number;
  tunnel_healthy: boolean;
  cu_rate_hourly: number;
  cu_spent_est: number;
  request_count: number;
  error_message: string;
  created_at: string;
  started_at: string | null;
  ready_at: string | null;
  last_activity_at: string | null;
  stopped_at: string | null;
}

export interface SystemStatus {
  mode: "mock" | "real";
  gpu_real_enabled: boolean;
  gateway_url: string;
  anthropic_url: string;
  tunnel_healthy: boolean;
  active_llm_session: SessionRecord | null;
  active_media_session?: SessionRecord | null;
  active_gpu_session?: SessionRecord | null;
  active_prep_sessions: SessionRecord[];
  cu_balance: number;
  cu_rate_hourly: number;
  live_colab_sessions: number;
  auto_start_on_request?: boolean;
  auth_enforced?: boolean;
  defaults?: {
    idle_timeout_min: number;
    max_duration_min: number;
    cu_budget_cap: number;
  };
}

export interface CuSnapshotRecord {
  id: number;
  session_id: string | null;
  balance: number;
  rate_hourly: number;
  note: string;
  created_at: string;
}

export interface DriveQuotaInfo {
  total_bytes: number;
  used_bytes: number;
  free_bytes: number;
  remote: string;
  root_path: string;
  configured: boolean;
  is_mock: boolean;
}

export interface DriveArtifactRecord {
  slug: string;
  kind: string;
  remote_path: string;
  size_bytes: number;
  status: string;
  updated_at: string;
}

export interface SessionLogRecord {
  id: number;
  session_id: string;
  phase: string;
  level: string;
  message: string;
  created_at: string;
}

export interface DoctorCheck {
  name: string;
  ok: boolean;
  version: string;
  detail: string;
  install_hint: string;
}

export interface DshStatus {
  node_installed: boolean;
  node_version: string;
  node_meets_dsh_floor: boolean;
  min_node_version: string;
  dsh_installed: boolean;
  npx_available: boolean;
  dsh_home: string;
  profile: string;
  patch_path: string;
  patch_exists: boolean;
  patch_preview: string;
  web_running: boolean;
  web_url: string;
}

export interface MediaWorkflowPreset {
  id: string;
  name: string;
  kind: MediaKind;
  mode: string;
  model_slug: string;
  recommended_gpu: GpuTier;
  description: string;
  requires_image: boolean;
  defaults: Record<string, number>;
}

export interface MediaJobRecord {
  id: string;
  session_id: string | null;
  workflow_id: string;
  kind: MediaKind;
  model_slug: string;
  gpu_tier: GpuTier;
  run_once: boolean;
  prompt: string;
  negative_prompt: string;
  params: Record<string, unknown>;
  input_files: string[];
  output_files: string[];
  status: MediaJobStatus;
  progress_pct: number;
  progress_detail: string;
  seed: number;
  elapsed_sec: number;
  error_message: string;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface HfInspectFile {
  filename: string;
  size_gb: number;
}

export interface HfInspectResult {
  hf_repo: string;
  slug: string;
  name: string;
  engine: EngineType;
  recommended_gpu: GpuTier;
  size_gb: number;
  min_vram_gb: number;
  storage_policy: StoragePolicy;
  description: string;
  is_lora: boolean;
  base_model: string;
  instance_prompt: string;
  selected_file: string;
  safetensors_files: HfInspectFile[];
  gguf_files: HfInspectFile[];
  engine_config: Record<string, unknown>;
}

export interface AuthUser {
  id: string;
  username: string;
}

export interface AuthStatus {
  auth_enforced: boolean;
  has_users: boolean;
  registration_open: boolean;
  authenticated: boolean;
  user: AuthUser | null;
}

export interface RuntimeMetrics {
  cpu_pct?: number;
  cpu_cores?: number;
  ram_used_bytes?: number;
  ram_total_bytes?: number;
  disk_used_bytes?: number;
  disk_total_bytes?: number;
  gpu_name?: string;
  gpu_util_pct?: number;
  gpu_temp_c?: number;
  vram_used_bytes?: number;
  vram_total_bytes?: number;
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export function getStoredApiKey(): string {
  try {
    return localStorage.getItem("colabby_api_key")?.trim() || "";
  } catch {
    return "";
  }
}

export function buildAuthHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra || {}) };
  const key = getStoredApiKey();
  if (key && !headers.Authorization) {
    headers.Authorization = `Bearer ${key}`;
  }
  return headers;
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const mergedHeaders = buildAuthHeaders({
    "Content-Type": "application/json",
    ...((init?.headers as Record<string, string> | undefined) || {}),
  });
  const res = await fetch(url, {
    credentials: "same-origin",
    ...init,
    headers: mergedHeaders,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const rawDetail = body?.detail;
    const detailMsg = Array.isArray(rawDetail)
      ? rawDetail
          .map((item: { msg?: string }) => item?.msg || "")
          .filter(Boolean)
          .join("; ")
      : typeof rawDetail === "string"
      ? rawDetail
      : "";
    throw new ApiError(res.status, detailMsg || body?.error?.message || `HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

export const api = {
  getAuthStatus: () => req<AuthStatus>("/api/auth/status"),
  register: (username: string, password: string) =>
    req<{ authenticated: boolean; user: AuthUser }>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    }),
  login: (username: string, password: string) =>
    req<{ authenticated: boolean; user: AuthUser }>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    }),
  logout: () =>
    req<{ authenticated: boolean }>("/api/auth/logout", {
      method: "POST",
    }),
  getSystemStatus: () => req<SystemStatus>("/api/system/status"),
  updateSystemSettings: (payload: { auto_start_on_request?: boolean }) =>
    req<{ auto_start_on_request: boolean }>("/api/system/settings", {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  getCuHistory: (limit = 30) =>
    req<{ snapshots: CuSnapshotRecord[] }>(`/api/cu/history?limit=${limit}`),
  getRuntimeMetrics: () =>
    req<{ available: boolean; session_id: string | null; metrics: RuntimeMetrics | null }>(
      "/api/system/runtime-metrics"
    ),
  getDoctor: () => req<{ checks: DoctorCheck[] }>("/api/system/doctor"),
  listModels: () => req<{ models: ModelRecord[] }>("/api/models"),
  inspectHfModel: (url_or_repo: string) =>
    req<HfInspectResult>("/api/models/inspect-hf", {
      method: "POST",
      body: JSON.stringify({ url_or_repo }),
    }),
  addModel: (payload: Record<string, unknown>) =>
    req<{ model: ModelRecord }>("/api/models", { method: "POST", body: JSON.stringify(payload) }),
  deleteModel: (slug: string) =>
    req<{ deleted: boolean }>(`/api/models/${encodeURIComponent(slug)}`, { method: "DELETE" }),
  getDriveStatus: (refresh = false) =>
    req<{ quota: DriveQuotaInfo; artifacts: DriveArtifactRecord[] }>(
      refresh ? "/api/drive/status?refresh=true" : "/api/drive/status"
    ),
  startDrivePrep: (slug: string) =>
    req<{ session: SessionRecord }>(`/api/drive/prep/${encodeURIComponent(slug)}`, {
      method: "POST",
    }),
  deleteDriveArtifact: (slug: string) =>
    req<{ deleted: boolean }>(`/api/drive/artifacts/${encodeURIComponent(slug)}`, {
      method: "DELETE",
    }),
  listSessions: () => req<{ sessions: SessionRecord[] }>("/api/sessions"),
  startSession: (payload: Record<string, unknown>) =>
    req<{ session: SessionRecord }>("/api/sessions/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateLifecycle: (id: string, payload: Record<string, unknown>) =>
    req<{ session: SessionRecord }>(`/api/sessions/${encodeURIComponent(id)}/lifecycle`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  saveSessionToDrive: (id: string) =>
    req<{ session: SessionRecord }>(`/api/sessions/${encodeURIComponent(id)}/save-to-drive`, {
      method: "POST",
    }),
  stopSession: (id: string) =>
    req<{ session: SessionRecord }>(`/api/sessions/${encodeURIComponent(id)}/stop`, {
      method: "POST",
    }),
  killAll: () =>
    req<{ cu_rate_hourly: number; remaining_colab_sessions: number }>("/api/sessions/kill-all", {
      method: "POST",
    }),
  getSessionLogs: (id: string) =>
    req<{ logs: SessionLogRecord[] }>(`/api/sessions/${encodeURIComponent(id)}/logs`),
  getDshStatus: () => req<DshStatus>("/api/harness/dsh"),
  syncDsh: () => req<{ synced: boolean; patch_path: string }>("/api/harness/dsh/sync", { method: "POST", body: "{}" }),
  launchDshWeb: () => req<{ running: boolean; url: string }>("/api/harness/dsh/launch", { method: "POST" }),
  stopDshWeb: () => req<{ running: boolean }>("/api/harness/dsh/stop", { method: "POST" }),
  getSnippets: () =>
    req<{
      active_model: string | null;
      snippets: Record<string, string>;
      mcp_server: Record<string, unknown>;
    }>("/api/harness/snippets"),
  listMediaWorkflows: () =>
    req<{
      workflows: MediaWorkflowPreset[];
      active_media_session: SessionRecord | null;
      active_llm_session: SessionRecord | null;
      comfy_url: string;
    }>("/api/media/workflows"),
  uploadMediaImage: async (file: File): Promise<{ filename: string; url: string }> => {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/media/uploads", {
      method: "POST",
      headers: buildAuthHeaders(),
      body: fd,
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new ApiError(res.status, body?.detail || `HTTP ${res.status}`);
    }
    return (await res.json()) as { filename: string; url: string };
  },
  listMediaJobs: () => req<{ jobs: MediaJobRecord[] }>("/api/media/jobs"),
  createMediaJob: (payload: Record<string, unknown>) =>
    req<{ job: MediaJobRecord }>("/api/media/jobs", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  cancelMediaJob: (id: string) =>
    req<{ job: MediaJobRecord }>(`/api/media/jobs/${encodeURIComponent(id)}/cancel`, {
      method: "POST",
    }),
  deleteMediaJob: (id: string) =>
    req<{ deleted: boolean }>(`/api/media/jobs/${encodeURIComponent(id)}`, { method: "DELETE" }),
};

export function formatBytes(bytes: number): string {
  if (!bytes) return "0 B";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  const idx = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  return `${(bytes / 1024 ** idx).toFixed(idx >= 3 ? 1 : 0)} ${units[idx]}`;
}
