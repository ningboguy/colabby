import { FormEvent, useState } from "react";
import { Cpu, Loader2, Lock, UserPlus } from "lucide-react";
import { api, AuthUser } from "../api";

interface AuthGateProps {
  registrationOpen: boolean;
  onAuthenticated: (user: AuthUser) => void;
}

export function AuthGate({ registrationOpen, onAuthenticated }: AuthGateProps) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError("");

    const trimmedUser = username.trim();
    if (!trimmedUser) {
      setError("Please enter a username.");
      return;
    }

    if (registrationOpen) {
      if (trimmedUser.length < 2) {
        setError("Username or email must be at least 2 characters.");
        return;
      }
      if (password.length < 8) {
        setError("Password must be at least 8 characters.");
        return;
      }
      if (password !== confirmPassword) {
        setError("Passwords do not match.");
        return;
      }
    }

    setSubmitting(true);
    try {
      const res = registrationOpen
        ? await api.register(trimmedUser, password)
        : await api.login(trimmedUser, password);
      onAuthenticated(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-zinc-950 px-4 text-zinc-100">
      <div className="w-full max-w-md rounded-2xl border border-zinc-800 bg-zinc-900/75 p-7 shadow-2xl">
        <div className="mb-6 flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-500/15 text-emerald-400 ring-1 ring-emerald-500/30">
            <Cpu className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-lg font-semibold tracking-tight text-zinc-100">Colabby</h1>
            <p className="text-xs text-zinc-400">
              {registrationOpen
                ? "First-time setup · Create your owner account"
                : "Sign in to access your Colab GPU control plane"}
            </p>
          </div>
        </div>

        {registrationOpen && (
          <div className="mb-5 rounded-lg border border-emerald-500/30 bg-emerald-950/30 px-3.5 py-2.5 text-xs text-emerald-200">
            No account exists yet. Create your username and password below—registration will lock
            automatically once this account is created.
          </div>
        )}

        {error && (
          <div className="mb-4 rounded-lg border border-red-500/40 bg-red-950/40 px-3.5 py-2.5 text-xs text-red-200">
            {error}
          </div>
        )}

        <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4">
          <div>
            <label htmlFor="colabby-username" className="mb-1.5 block text-xs font-medium text-zinc-300">
              Username or Email
            </label>
            <input
              id="colabby-username"
              type="text"
              required
              autoFocus
              autoComplete="username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder={registrationOpen ? "e.g. admin or admin@example.com" : "Username or email"}
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3.5 py-2.5 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-emerald-500 focus:outline-none"
            />
          </div>

          <div>
            <label htmlFor="colabby-password" className="mb-1.5 block text-xs font-medium text-zinc-300">
              Password
            </label>
            <input
              id="colabby-password"
              type="password"
              required
              autoComplete={registrationOpen ? "new-password" : "current-password"}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder={registrationOpen ? "At least 8 characters" : "Password"}
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3.5 py-2.5 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-emerald-500 focus:outline-none"
            />
          </div>

          {registrationOpen && (
            <div>
              <label
                htmlFor="colabby-confirm-password"
                className="mb-1.5 block text-xs font-medium text-zinc-300"
              >
                Confirm Password
              </label>
              <input
                id="colabby-confirm-password"
                type="password"
                required
                autoComplete="new-password"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                placeholder="Re-enter password"
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3.5 py-2.5 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-emerald-500 focus:outline-none"
              />
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-zinc-950 transition hover:bg-emerald-400 disabled:opacity-50"
          >
            {submitting ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : registrationOpen ? (
              <UserPlus className="h-4 w-4" />
            ) : (
              <Lock className="h-4 w-4" />
            )}
            {submitting
              ? registrationOpen
                ? "Creating Account..."
                : "Signing In..."
              : registrationOpen
              ? "Create Account & Sign In"
              : "Sign In"}
          </button>
        </form>
      </div>
    </div>
  );
}
