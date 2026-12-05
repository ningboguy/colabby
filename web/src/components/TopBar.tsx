import { Power, Cpu, Radio, ShieldAlert, LogOut } from "lucide-react";
import { AuthUser, SystemStatus } from "../api";

interface TopBarProps {
  status: SystemStatus | null;
  activeTab: string;
  onTabChange: (tab: string) => void;
  onKillAll: () => void;
  killing: boolean;
  user?: AuthUser | null;
  onLogout?: () => void;
}

const TABS = [
  { id: "dashboard", label: "Dashboard" },
  { id: "models", label: "Models & Drive" },
  { id: "harness", label: "Harness & Clients" },
  { id: "logs", label: "Logs & Doctor" },
];

export function TopBar({
  status,
  activeTab,
  onTabChange,
  onKillAll,
  killing,
  user,
  onLogout,
}: TopBarProps) {
  const active = status?.active_gpu_session ?? status?.active_llm_session;
  const rate = status?.cu_rate_hourly ?? 0;

  return (
    <header className="sticky top-0 z-30 border-b border-zinc-800 bg-zinc-950/90 backdrop-blur">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-400 ring-1 ring-emerald-500/30">
            <Cpu className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-semibold tracking-tight text-zinc-100">Colabby</span>
              <span
                className={`rounded-full px-2 py-0.5 text-xs font-medium ${
                  status?.mode === "real"
                    ? "bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/30"
                    : "bg-zinc-800 text-zinc-300"
                }`}
              >
                {status?.mode === "real" ? "LIVE GPU" : "MOCK · 0 CU"}
              </span>
            </div>
            <p className="text-xs text-zinc-400">On-demand Colab LLM & DeepSeek Harness Studio</p>
          </div>
        </div>

        <nav className="flex items-center gap-1 rounded-lg bg-zinc-900 p-1">
          {TABS.map((t) => (
            <button
              key={t.id}
              onClick={() => onTabChange(t.id)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
                activeTab === t.id
                  ? "bg-zinc-100 text-zinc-950"
                  : "text-zinc-400 hover:text-zinc-100"
              }`}
            >
              {t.label}
            </button>
          ))}
        </nav>

        <div className="flex items-center gap-3">
          <div className="hidden text-right text-xs sm:block">
            <div className="flex items-center justify-end gap-1.5 font-medium text-zinc-200">
              <Radio
                className={`h-3.5 w-3.5 ${
                  active && status?.tunnel_healthy ? "text-emerald-400" : "text-zinc-500"
                }`}
              />
              <span>{active ? `${active.gpu_tier} · ${active.status}` : "Idle (0.00 CU/hr)"}</span>
            </div>
            <div className="text-zinc-400">
              Balance: <span className="text-zinc-200">{status?.cu_balance?.toFixed(1) ?? "—"} CU</span>{" "}
              · Burn: <span className={rate > 0 ? "text-amber-300" : "text-emerald-400"}>{rate.toFixed(2)}/hr</span>
            </div>
          </div>

          <button
            onClick={onKillAll}
            disabled={killing}
            title="Stop all tunnels & Colab runtimes immediately"
            className="inline-flex items-center gap-1.5 rounded-lg bg-red-600/90 px-3 py-2 text-xs font-semibold text-white shadow hover:bg-red-500 disabled:opacity-50"
          >
            {killing ? <ShieldAlert className="h-3.5 w-3.5 animate-pulse" /> : <Power className="h-3.5 w-3.5" />}
            Kill All GPUs
          </button>

          {user && onLogout && (
            <button
              onClick={onLogout}
              title={`Sign out (${user.username})`}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-2 text-xs font-medium text-zinc-300 hover:border-zinc-700 hover:text-white"
            >
              <LogOut className="h-3.5 w-3.5" />
              <span className="hidden md:inline">{user.username}</span>
            </button>
          )}
        </div>
      </div>
    </header>
  );
}
