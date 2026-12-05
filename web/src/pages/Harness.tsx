import { useEffect, useState } from "react";
import {
  Check,
  Copy,
  ExternalLink,
  Loader2,
  RefreshCw,
  Send,
  Sparkles,
  Terminal,
  Zap,
} from "lucide-react";
import { api, buildAuthHeaders, DshStatus, ModelRecord, SystemStatus } from "../api";
import { MediaStudio } from "../components/MediaStudio";

interface HarnessProps {
  status: SystemStatus | null;
  models: ModelRecord[];
  subTab: "llm" | "studio";
  onSubTabChange: (tab: "llm" | "studio") => void;
  onRefresh: () => void;
  onSelectLogSession: (id: string) => void;
}

export function Harness({
  status,
  models,
  subTab,
  onSubTabChange,
  onRefresh,
  onSelectLogSession,
}: HarnessProps) {
  const llmModels = models.filter((m) => m.engine !== "comfyui");
  const [dsh, setDsh] = useState<DshStatus | null>(null);
  const [snippets, setSnippets] = useState<Record<string, string>>({});
  const [mcpConfig, setMcpConfig] = useState<Record<string, unknown>>({});
  const [activeModel, setActiveModel] = useState<string>("glm-5.3-flash-2.51bpw");
  const [notice, setNotice] = useState("");
  const [prompt, setPrompt] = useState("Hello! Reply with one short sentence.");
  const [streamMode, setStreamMode] = useState(true);
  const [reply, setReply] = useState("");
  const [chatStats, setChatStats] = useState<{
    ttftMs: number | null;
    tokens: number;
    tokPerSec: number | null;
  } | null>(null);
  const [testing, setTesting] = useState(false);
  const [launchingDsh, setLaunchingDsh] = useState(false);
  const [copiedKey, setCopiedKey] = useState<string>("");

  const load = async () => {
    const [d, s] = await Promise.all([api.getDshStatus(), api.getSnippets()]);
    setDsh(d);
    setSnippets(s.snippets);
    setMcpConfig(s.mcp_server);
    if (s.active_model) setActiveModel(s.active_model);
  };

  useEffect(() => {
    void load();
  }, [status?.active_llm_session?.model_slug]);

  const copySnippet = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      setTimeout(() => {
        setCopiedKey((prev) => (prev === key ? "" : prev));
      }, 1800);
    } catch {
      setNotice("Clipboard write failed; select and copy manually.");
    }
  };

  const handleSync = async () => {
    setNotice("");
    const res = await api.syncDsh();
    setNotice(`Synced Colabby provider to ${res.patch_path}`);
    await load();
  };

  const handleLaunch = async () => {
    setNotice("");
    setLaunchingDsh(true);
    try {
      const res = await api.launchDshWeb();
      setNotice(`DeepSeek Harness Web UI started at ${res.url}`);
      await load();
    } catch (e) {
      setNotice(e instanceof Error ? e.message : String(e));
    } finally {
      setLaunchingDsh(false);
    }
  };

  const handleToggleAutoBoot = async () => {
    await api.updateSystemSettings({
      auto_start_on_request: !status?.auto_start_on_request,
    });
    onRefresh();
  };

  const handleTestChat = async () => {
    setTesting(true);
    setReply("");
    setChatStats(null);
    const t0 = performance.now();
    try {
      const res = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: buildAuthHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({
          model: activeModel,
          stream: streamMode,
          messages: [{ role: "user", content: prompt }],
        }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        setReply(errData?.error?.message || `HTTP ${res.status}`);
        return;
      }

      if (!streamMode || !res.body) {
        const data = await res.json();
        const elapsedSec = Math.max(0.01, (performance.now() - t0) / 1000);
        const content = data?.choices?.[0]?.message?.content || JSON.stringify(data);
        const compTokens =
          Number(data?.usage?.completion_tokens) || Math.max(1, Math.round(content.length / 4));
        setReply(content);
        setChatStats({
          ttftMs: Math.round(elapsedSec * 1000),
          tokens: compTokens,
          tokPerSec: Number((compTokens / elapsedSec).toFixed(1)),
        });
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let fullText = "";
      let chunkCount = 0;
      let ttftMs: number | null = null;
      let firstTokenTime = t0;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (!payload || payload === "[DONE]") continue;
          try {
            const parsed = JSON.parse(payload);
            const piece = parsed?.choices?.[0]?.delta?.content;
            if (typeof piece === "string" && piece.length > 0) {
              if (ttftMs === null) {
                firstTokenTime = performance.now();
                ttftMs = Math.round(firstTokenTime - t0);
              }
              fullText += piece;
              chunkCount += 1;
              setReply(fullText);
              const genSec = Math.max(0.02, (performance.now() - firstTokenTime) / 1000);
              setChatStats({
                ttftMs,
                tokens: chunkCount,
                tokPerSec: chunkCount > 1 ? Number((chunkCount / genSec).toFixed(1)) : null,
              });
            }
          } catch {
            // ignore partial SSE comments
          }
        }
      }
      if (!fullText) {
        setReply("(Empty completion)");
      }
    } catch (e) {
      setReply(e instanceof Error ? e.message : String(e));
    } finally {
      setTesting(false);
    }
  };

  const mcpJson = JSON.stringify(mcpConfig, null, 2);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-2 rounded-xl border border-zinc-800 bg-zinc-900/60 p-1.5">
        <button
          onClick={() => onSubTabChange("llm")}
          className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
            subTab === "llm"
              ? "bg-emerald-500 text-zinc-950"
              : "text-zinc-400 hover:text-zinc-100"
          }`}
        >
          <Terminal className="h-3.5 w-3.5" />
          LLM &amp; DeepSeek Harness
        </button>
        <button
          onClick={() => onSubTabChange("studio")}
          className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
            subTab === "studio"
              ? "bg-violet-500 text-white"
              : "text-zinc-400 hover:text-zinc-100"
          }`}
        >
          <Sparkles className="h-3.5 w-3.5" />
          Image &amp; Video Studio
        </button>
      </div>

      {subTab === "studio" ? (
        <MediaStudio
          status={status}
          models={models}
          onRefresh={onRefresh}
          onSelectLogSession={onSelectLogSession}
        />
      ) : (
        <>
          {notice && (
            <div className="rounded-lg border border-zinc-700 bg-zinc-900 px-4 py-2.5 text-xs text-zinc-200">
              {notice}
            </div>
          )}

          {/* DeepSeek Harness Card */}
          <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="flex items-center gap-2 text-base font-semibold text-zinc-100">
                  <Terminal className="h-4 w-4 text-emerald-400" />
                  DeepSeek Harness (dsh) Integration
                </h2>
                <p className="text-xs text-zinc-400">
                  Patch path: <span className="font-mono">{dsh?.patch_path}</span>
                  {dsh?.web_url && (
                    <>
                      {" · "}
                      Web UI:{" "}
                      <span className="font-mono text-zinc-300">
                        {dsh.web_url.split("?")[0]}
                      </span>
                    </>
                  )}
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  onClick={handleSync}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-emerald-400"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Sync dsh Profile
                </button>
                {dsh?.web_running ? (
                  <>
                    <a
                      href={dsh.web_url}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500/20 px-3 py-1.5 text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/40 hover:bg-emerald-500/30"
                    >
                      <ExternalLink className="h-3.5 w-3.5" />
                      Open dsh Web UI
                    </a>
                    <button
                      onClick={() => api.stopDshWeb().then(load)}
                      className="rounded-lg bg-red-600/80 px-3 py-1.5 text-xs font-semibold text-white hover:bg-red-500"
                    >
                      Stop dsh web
                    </button>
                  </>
                ) : (
                  <button
                    onClick={handleLaunch}
                    disabled={launchingDsh}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-50"
                  >
                    {launchingDsh ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <ExternalLink className="h-3.5 w-3.5" />
                    )}
                    {launchingDsh ? "Starting dsh..." : "Launch dsh web"}
                  </button>
                )}
              </div>
            </div>

            {dsh && !dsh.node_meets_dsh_floor && (
              <div className="mt-3 rounded-lg border border-amber-500/40 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
                Detected Node {dsh.node_version || "none"}. DeepSeek Harness requires Node &gt;={" "}
                {dsh.min_node_version} (e.g. <code>fnm install 24.22.3 && fnm use 24.22.3</code>).
              </div>
            )}

            <pre className="mt-4 max-h-56 overflow-auto rounded-lg bg-zinc-950 p-3 font-mono text-xs text-zinc-300 ring-1 ring-zinc-800">
              {dsh?.patch_preview || "# Loading..."}
            </pre>
          </section>

          {/* Streaming Playground through /v1/chat/completions */}
          <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-zinc-400">
                Test Local Gateway (/v1/chat/completions)
              </h2>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <button
                  type="button"
                  onClick={() => void handleToggleAutoBoot()}
                  className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-medium ring-1 transition ${
                    status?.auto_start_on_request
                      ? "bg-sky-500/20 text-sky-300 ring-sky-500/40"
                      : "bg-zinc-800 text-zinc-400 ring-zinc-700 hover:text-zinc-200"
                  }`}
                >
                  <Zap className="h-3 w-3" />
                  Auto-Boot: {status?.auto_start_on_request ? "ON" : "OFF"}
                </button>
                <label className="inline-flex cursor-pointer items-center gap-1.5 text-zinc-300">
                  <input
                    type="checkbox"
                    checked={streamMode}
                    onChange={(e) => setStreamMode(e.target.checked)}
                    className="rounded border-zinc-600 accent-emerald-500"
                  />
                  Stream SSE
                </label>
              </div>
            </div>

            <div className="flex flex-wrap gap-2">
              {llmModels.length > 0 && (
                <select
                  value={activeModel}
                  onChange={(e) => setActiveModel(e.target.value)}
                  className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-200"
                >
                  {llmModels.map((m) => (
                    <option key={m.slug} value={m.slug}>
                      {m.slug}
                    </option>
                  ))}
                </select>
              )}
              <input
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !testing) void handleTestChat();
                }}
                className="min-w-[220px] flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100"
              />
              <button
                onClick={() => void handleTestChat()}
                disabled={testing}
                className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-100 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-white disabled:opacity-50"
              >
                {testing ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Send className="h-3.5 w-3.5" />
                )}
                Send
              </button>
            </div>

            {chatStats && (
              <div className="mt-2.5 flex flex-wrap gap-3 font-mono text-[11px] text-zinc-400">
                {chatStats.ttftMs !== null && (
                  <span>
                    TTFT: <strong className="text-emerald-300">{chatStats.ttftMs} ms</strong>
                  </span>
                )}
                <span>
                  Chunks/Tokens: <strong className="text-zinc-200">{chatStats.tokens}</strong>
                </span>
                {chatStats.tokPerSec !== null && (
                  <span>
                    Speed:{" "}
                    <strong className="text-emerald-300">{chatStats.tokPerSec} tok/s</strong>
                  </span>
                )}
              </div>
            )}

            {reply && (
              <div className="mt-3 whitespace-pre-wrap rounded-lg bg-zinc-950 p-3 text-xs text-zinc-200 ring-1 ring-zinc-800">
                {reply}
              </div>
            )}
          </section>

          {/* Snippets with one-click Copy */}
          <div className="grid gap-4 md:grid-cols-2">
            {Object.entries(snippets).map(([label, code]) => (
              <section key={label} className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
                <div className="mb-2 flex items-center justify-between">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                    {label}
                  </h3>
                  <button
                    type="button"
                    onClick={() => void copySnippet(label, code)}
                    className="inline-flex items-center gap-1 rounded bg-zinc-800 px-2 py-1 text-[11px] text-zinc-300 hover:bg-zinc-700 hover:text-white"
                  >
                    {copiedKey === label ? (
                      <>
                        <Check className="h-3 w-3 text-emerald-400" />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="h-3 w-3" />
                        Copy
                      </>
                    )}
                  </button>
                </div>
                <pre className="overflow-x-auto rounded-lg bg-zinc-950 p-3 font-mono text-xs text-zinc-300 ring-1 ring-zinc-800">
                  {code}
                </pre>
              </section>
            ))}
            <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 md:col-span-2">
              <div className="mb-2 flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                  Colabby MCP Server (for dsh / Claude Code)
                </h3>
                <button
                  type="button"
                  onClick={() => void copySnippet("mcp", mcpJson)}
                  className="inline-flex items-center gap-1 rounded bg-zinc-800 px-2 py-1 text-[11px] text-zinc-300 hover:bg-zinc-700 hover:text-white"
                >
                  {copiedKey === "mcp" ? (
                    <>
                      <Check className="h-3 w-3 text-emerald-400" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" />
                      Copy JSON
                    </>
                  )}
                </button>
              </div>
              <pre className="overflow-x-auto rounded-lg bg-zinc-950 p-3 font-mono text-xs text-zinc-300 ring-1 ring-zinc-800">
                {mcpJson}
              </pre>
            </section>
          </div>
        </>
      )}
    </div>
  );
}
