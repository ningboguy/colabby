import { useEffect, useRef, useState } from "react";
import { CheckCircle2, AlertTriangle } from "lucide-react";
import { api, DoctorCheck, SessionLogRecord, SessionRecord } from "../api";

interface LogsProps {
  sessions: SessionRecord[];
  selectedSessionId: string;
  onSelectSession: (id: string) => void;
}

export function Logs({ sessions, selectedSessionId, onSelectSession }: LogsProps) {
  const [logs, setLogs] = useState<SessionLogRecord[]>([]);
  const [checks, setChecks] = useState<DoctorCheck[]>([]);
  const logBoxRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = logBoxRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [logs]);

  useEffect(() => {
    void api.getDoctor().then((res) => setChecks(res.checks));
  }, []);

  useEffect(() => {
    if (!selectedSessionId) {
      setLogs([]);
      return;
    }
    let active = true;
    void api.getSessionLogs(selectedSessionId).then((res) => {
      if (active) setLogs(res.logs);
    });
    const es = new EventSource(`/api/sessions/${encodeURIComponent(selectedSessionId)}/logs/stream`);
    es.onmessage = (ev) => {
      try {
        const entry = JSON.parse(ev.data) as SessionLogRecord;
        setLogs((prev) => (prev.some((x) => x.id === entry.id) ? prev : [...prev, entry]));
      } catch {
        // ignore keepalive parse errors
      }
    };
    return () => {
      active = false;
      es.close();
    };
  }, [selectedSessionId]);

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-zinc-400">
            Live Session Logs
          </h2>
          <select
            value={selectedSessionId}
            onChange={(e) => onSelectSession(e.target.value)}
            className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100"
          >
            <option value="">Select session...</option>
            {sessions.map((s) => (
              <option key={s.id} value={s.id}>
                {s.id} · {s.model_slug} ({s.status})
              </option>
            ))}
          </select>
        </div>

        <div
          ref={logBoxRef}
          className="h-72 overflow-y-auto rounded-lg bg-zinc-950 p-3 font-mono text-xs ring-1 ring-zinc-800"
        >
          {logs.length === 0 ? (
            <div className="text-zinc-500">Select or start a session to inspect streaming logs.</div>
          ) : (
            logs.map((entry) => {
              const isTransfer =
                entry.message.includes("[download]") || entry.message.includes("NOTICE:");
              return (
                <div key={entry.id} className="leading-relaxed">
                  <span className="text-zinc-500">[{entry.phase}]</span>{" "}
                  <span
                    className={
                      entry.level === "error"
                        ? "text-red-400"
                        : entry.level === "warning"
                        ? "text-amber-300"
                        : isTransfer
                        ? "text-emerald-300"
                        : "text-zinc-200"
                    }
                  >
                    {entry.message}
                  </span>
                </div>
              );
            })
          )}
        </div>
      </section>

      <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-5">
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wider text-zinc-400">
          Environment Doctor
        </h2>
        <div className="grid gap-3 md:grid-cols-2">
          {checks.map((c) => (
            <div
              key={c.name}
              className="rounded-lg border border-zinc-800 bg-zinc-950/60 p-3 text-xs"
            >
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 font-semibold text-zinc-100">
                  {c.ok ? (
                    <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  ) : (
                    <AlertTriangle className="h-4 w-4 text-amber-400" />
                  )}
                  {c.name}
                </span>
                <span className="font-mono text-zinc-400">{c.version}</span>
              </div>
              <p className="mt-1 text-zinc-400">{c.detail}</p>
              {!c.ok && c.install_hint && (
                <pre className="mt-2 overflow-x-auto rounded bg-zinc-900 p-2 font-mono text-[11px] text-amber-200">
                  {c.install_hint}
                </pre>
              )}
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
