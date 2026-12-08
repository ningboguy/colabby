import { useCallback, useEffect, useState } from "react";
import {
  api,
  ApiError,
  AuthStatus,
  AuthUser,
  DriveArtifactRecord,
  DriveQuotaInfo,
  ModelRecord,
  SessionRecord,
  SystemStatus,
} from "./api";
import { AuthGate } from "./components/AuthGate";
import { TopBar } from "./components/TopBar";
import { Dashboard } from "./pages/Dashboard";
import { Models } from "./pages/Models";
import { Harness } from "./pages/Harness";
import { Logs } from "./pages/Logs";

export function App() {
  const [authChecked, setAuthChecked] = useState(false);
  const [authStatus, setAuthStatus] = useState<AuthStatus | null>(null);
  const [tab, setTab] = useState("dashboard");
  const [harnessSubTab, setHarnessSubTab] = useState<"llm" | "studio">("llm");
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [sessions, setSessions] = useState<SessionRecord[]>([]);
  const [quota, setQuota] = useState<DriveQuotaInfo | null>(null);
  const [artifacts, setArtifacts] = useState<DriveArtifactRecord[]>([]);
  const [driveError, setDriveError] = useState<string | null>(null);
  const [driveLoading, setDriveLoading] = useState(false);
  const [selectedLogSession, setSelectedLogSession] = useState("");
  const [killing, setKilling] = useState(false);

  const checkAuth = useCallback(async () => {
    try {
      const res = await api.getAuthStatus();
      setAuthStatus(res);
    } catch {
      // Fallback to unauthenticated gate if backend is temporarily unreachable
    } finally {
      setAuthChecked(true);
    }
  }, []);

  useEffect(() => {
    void checkAuth();
  }, [checkAuth]);

  const isAuthed = Boolean(authStatus && (!authStatus.auth_enforced || authStatus.authenticated));

  const handleMaybeUnauthorized = useCallback(
    (res: PromiseSettledResult<unknown>) => {
      if (res.status === "rejected" && res.reason instanceof ApiError && res.reason.status === 401) {
        void checkAuth();
      }
    },
    [checkAuth]
  );

  const refreshLive = useCallback(async () => {
    const [stRes, ssRes] = await Promise.allSettled([
      api.getSystemStatus(),
      api.listSessions(),
    ]);
    handleMaybeUnauthorized(stRes);
    handleMaybeUnauthorized(ssRes);
    if (stRes.status === "fulfilled") {
      setStatus(stRes.value);
    }
    if (ssRes.status === "fulfilled") {
      setSessions(ssRes.value.sessions);
      if (!selectedLogSession && ssRes.value.sessions.length > 0) {
        setSelectedLogSession(ssRes.value.sessions[0].id);
      }
    }
  }, [handleMaybeUnauthorized, selectedLogSession]);

  const refreshDrive = useCallback(
    async (force = false) => {
      setDriveLoading(true);
      try {
        const dr = await api.getDriveStatus(force);
        setQuota(dr.quota);
        setArtifacts(dr.artifacts);
        setDriveError(null);
        const md = await api.listModels().catch(() => null);
        if (md) {
          setModels(md.models);
        }
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) {
          void checkAuth();
          return;
        }
        setQuota(null);
        setDriveError(err instanceof Error ? err.message : String(err));
      } finally {
        setDriveLoading(false);
      }
    },
    [checkAuth]
  );

  const refreshAll = useCallback(async () => {
    setDriveLoading(true);
    const [stRes, mdRes, ssRes, drRes] = await Promise.allSettled([
      api.getSystemStatus(),
      api.listModels(),
      api.listSessions(),
      api.getDriveStatus(),
    ]);
    setDriveLoading(false);
    handleMaybeUnauthorized(stRes);
    handleMaybeUnauthorized(mdRes);
    handleMaybeUnauthorized(ssRes);
    handleMaybeUnauthorized(drRes);
    if (stRes.status === "fulfilled") {
      setStatus(stRes.value);
    }
    if (mdRes.status === "fulfilled") {
      setModels(mdRes.value.models);
    }
    if (ssRes.status === "fulfilled") {
      setSessions(ssRes.value.sessions);
      if (!selectedLogSession && ssRes.value.sessions.length > 0) {
        setSelectedLogSession(ssRes.value.sessions[0].id);
      }
    }
    if (drRes.status === "fulfilled") {
      setQuota(drRes.value.quota);
      setArtifacts(drRes.value.artifacts);
      setDriveError(null);
    } else if (
      !(drRes.reason instanceof ApiError && drRes.reason.status === 401)
    ) {
      setQuota(null);
      setDriveError(
        drRes.reason instanceof Error ? drRes.reason.message : String(drRes.reason)
      );
    }
  }, [handleMaybeUnauthorized, selectedLogSession]);

  useEffect(() => {
    if (!isAuthed) return;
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
  }, [isAuthed, refreshAll, refreshLive]);

  const handleAuthenticated = (user: AuthUser) => {
    setAuthStatus((prev) => ({
      auth_enforced: prev?.auth_enforced ?? true,
      has_users: true,
      registration_open: false,
      authenticated: true,
      user,
    }));
  };

  const handleLogout = async () => {
    try {
      await api.logout();
    } finally {
      setStatus(null);
      setSessions([]);
      setQuota(null);
      setArtifacts([]);
      setDriveError(null);
      await checkAuth();
    }
  };

  const handleTabChange = (nextTab: string) => {
    setTab(nextTab);
    if (nextTab === "models" && isAuthed && (!quota || driveError) && !driveLoading) {
      void refreshDrive(true);
    }
  };

  const handleKillAll = async () => {
    setKilling(true);
    try {
      await api.killAll();
      await refreshAll();
    } finally {
      setKilling(false);
    }
  };

  if (!authChecked) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-zinc-950 text-xs text-zinc-400">
        Loading Colabby...
      </div>
    );
  }

  if (authStatus?.auth_enforced && !authStatus.authenticated) {
    return (
      <AuthGate
        registrationOpen={authStatus.registration_open}
        onAuthenticated={handleAuthenticated}
      />
    );
  }

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <TopBar
        status={status}
        activeTab={tab}
        onTabChange={handleTabChange}
        onKillAll={handleKillAll}
        killing={killing}
        user={authStatus?.user ?? null}
        onLogout={authStatus?.user ? () => void handleLogout() : undefined}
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
            driveError={driveError}
            driveLoading={driveLoading}
            activePrepSessions={status?.active_prep_sessions ?? []}
            onRefresh={() => void refreshAll()}
            onRefreshDrive={() => void refreshDrive(true)}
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
