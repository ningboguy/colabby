import { useCallback, useEffect, useState } from "react";
import {
  api,
  DriveArtifactRecord,
  DriveQuotaInfo,
  ModelRecord,
  SessionRecord,
  SystemStatus,
} from "./api";
import { TopBar } from "./components/TopBar";
import { Dashboard } from "./pages/Dashboard";
import { Models } from "./pages/Models";
import { Harness } from "./pages/Harness";
import { Logs } from "./pages/Logs";

export function App() {
  const [tab, setTab] = useState("dashboard");
  const [harnessSubTab, setHarnessSubTab] = useState<"llm" | "studio">("llm");
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [sessions, setSessions] = useState<SessionRecord[]>([]);
  const [quota, setQuota] = useState<DriveQuotaInfo | null>(null);
  const [artifacts, setArtifacts] = useState<DriveArtifactRecord[]>([]);
  const [selectedLogSession, setSelectedLogSession] = useState("");
  const [killing, setKilling] = useState(false);

  const refreshLive = useCallback(async () => {
    const [st, ss] = await Promise.all([api.getSystemStatus(), api.listSessions()]);
    setStatus(st);
    setSessions(ss.sessions);
    if (!selectedLogSession && ss.sessions.length > 0) {
      setSelectedLogSession(ss.sessions[0].id);
    }
  }, [selectedLogSession]);

  const refreshAll = useCallback(async () => {
    const [st, md, ss, dr] = await Promise.all([
      api.getSystemStatus(),
      api.listModels(),
      api.listSessions(),
      api.getDriveStatus(),
    ]);
    setStatus(st);
    setModels(md.models);
    setSessions(ss.sessions);
    setQuota(dr.quota);
    setArtifacts(dr.artifacts);
    if (!selectedLogSession && ss.sessions.length > 0) {
      setSelectedLogSession(ss.sessions[0].id);
    }
  }, [selectedLogSession]);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const scheduleNext = () => {
      if (cancelled) return;
      timer = setTimeout(async () => {
        try {
          await refreshLive();
        } catch {
          // ignore transient poll failures
        }
        scheduleNext();
      }, 4000);
    };

    void refreshAll().finally(scheduleNext);
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [refreshAll, refreshLive]);

  const handleKillAll = async () => {
    setKilling(true);
    try {
      await api.killAll();
      await refreshAll();
    } finally {
      setKilling(false);
    }
  };

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <TopBar
        status={status}
        activeTab={tab}
        onTabChange={setTab}
        onKillAll={handleKillAll}
        killing={killing}
      />
      <main className="mx-auto max-w-6xl px-4 py-6">
        {tab === "dashboard" && (
          <Dashboard
            status={status}
            models={models}
            sessions={sessions}
            onRefresh={() => void refreshAll()}
            onSelectLogSession={(id) => {
              setSelectedLogSession(id);
              setTab("logs");
            }}
            onOpenMediaStudio={() => {
              setHarnessSubTab("studio");
              setTab("harness");
            }}
          />
        )}
        {tab === "models" && (
          <Models
            models={models}
            quota={quota}
            artifacts={artifacts}
            activePrepSessions={status?.active_prep_sessions ?? []}
            onRefresh={() => void refreshAll()}
            onSelectLogSession={(id) => {
              setSelectedLogSession(id);
              setTab("logs");
            }}
            onOpenMediaStudio={() => {
              setHarnessSubTab("studio");
              setTab("harness");
            }}
          />
        )}
        {tab === "harness" && (
          <Harness
            status={status}
            models={models}
            subTab={harnessSubTab}
            onSubTabChange={setHarnessSubTab}
            onRefresh={() => void refreshAll()}
            onSelectLogSession={(id) => {
              setSelectedLogSession(id);
              setTab("logs");
            }}
          />
        )}
        {tab === "logs" && (
          <Logs
            sessions={sessions}
            selectedSessionId={selectedLogSession}
            onSelectSession={setSelectedLogSession}
          />
        )}
      </main>
    </div>
  );
}

export default App;
