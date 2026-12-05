# Colabby

**English** | [简体中文](README.zh-CN.md)

Self-hosted Google Colab GPU control plane for serving open-weight LLMs (`Project Maya`, `llama.cpp`, `vLLM`) and image/video diffusion workflows (`ComfyUI`), caching models & prebuilt CUDA binaries to Google Drive via `rclone`, and exposing a unified **OpenAI + Anthropic API gateway** with strict Compute Unit (CU) cost guardrails.

Designed to run 24/7 on a lightweight **Linux VPS** (1–2 vCPU, 1–2 GB RAM, no GPU required) as an always-on control plane that spins up ephemeral Google Colab GPUs (`T4`, `L4`, `A100`, `G4` Blackwell 96 GB) on demand and tears them down automatically when idle.

> **Safe by default**: `GPU_REAL_ENABLED=0` boots Colabby in full zero-CU mock mode (`0.00 CU/hr`) with an in-process mock LLM, ComfyUI, and metrics server so you can verify your VPS deployment, HTTPS reverse proxy, and authentication before touching real Colab quotas.

---

## Table of Contents

- [Architecture & Design](#architecture--design)
  - [High-Level Topology](#high-level-topology)
  - [Core Design Decisions](#core-design-decisions)
  - [Session Lifecycle & Safety Guardrails](#session-lifecycle--safety-guardrails)
  - [Engine Runners & Caching Strategy](#engine-runners--caching-strategy)
  - [Security & VPS Auth Model](#security--vps-auth-model)
- [Deploying on a Linux VPS](#deploying-on-a-linux-vps)
  - [1. VPS Prerequisites](#1-vps-prerequisites)
  - [2. Install Colabby & Build Web UI](#2-install-colabby--build-web-ui)
  - [3. Authenticate Google Colab & Google Drive (Headless VPS)](#3-authenticate-google-colab--google-drive-headless-vps)
  - [4. Configure `.env` for Production](#4-configure-env-for-production)
  - [5. Run Under `systemd`](#5-run-under-systemd)
  - [6. Put Behind HTTPS (Caddy, Nginx, or Cloudflare Tunnel)](#6-put-behind-https-caddy-nginx-or-cloudflare-tunnel)
  - [7. First-Time Owner Sign-Up & Verification](#7-first-time-owner-sign-up--verification)
- [Client Integrations (OpenAI, Anthropic, Claude Code, dsh, MCP)](#client-integrations)
- [Local Development (Mock Mode — 0 CU)](#local-development-mock-mode--0-cu)
- [Built-in Model Catalog & Media Workflows](#built-in-model-catalog--media-workflows)
- [Environment Configuration Reference](#environment-configuration-reference)
- [Running Tests & Checks](#running-tests--checks)

---

## Architecture & Design

### High-Level Topology

Colabby separates the **always-on control plane** (your VPS) from the **ephemeral GPU compute plane** (Google Colab) and the **persistent artifact store** (Google Drive Vault):

```mermaid
flowchart LR
    subgraph Clients["External Clients & Browser"]
        UI["Browser SPA (React + Vite)"]
        OAI["OpenAI / Claude Code / dsh / MCP"]
    end

    subgraph VPS["Always-On VPS (1-2 vCPU, No GPU)"]
        Proxy["HTTPS Reverse Proxy (Caddy / Nginx / CF Tunnel)"]
        subgraph App["Colabby Control Plane (FastAPI, --workers 1)"]
            Auth["Auth Gate (Cookie + API Key + Rate Limiter)"]
            GW["Unified Gateway (/v1 OpenAI + Anthropic + Images)"]
            Orch["Session Orchestrator & Media Worker"]
            WD["Watchdog (15s) + Detached Kill-Switch"]
            DB[("SQLite WAL (data/colabby.db)")]
            Vault["Drive Vault Manager (rclone)"]
            Tunnel["Self-Healing SSH ControlMaster Tunnel"]
        end
    end

    subgraph Colab["Ephemeral Google Colab VM (T4 / L4 / A100 / G4 / CPU)"]
        Engine["Engine Server (Maya / llama-server / vLLM / ComfyUI) :8090 or :8188"]
        Metrics["Stdlib Telemetry Sidecar :8199"]
    end

    GDrive[("Google Drive Vault (Models + CUDA Bins + Drafters)")]
    HF[("Hugging Face Hub")]

    UI -->|HTTPS + HttpOnly Cookie| Proxy
    OAI -->|HTTPS + Bearer API Key| Proxy
    Proxy --> Auth
    Auth --> GW
    Auth --> Orch
    GW --> Tunnel
    Orch --> DB
    WD --> Orch
    Orch -->|google-colab-cli| Colab
    Tunnel <-->|SSH -L :18100 & :18101| Engine
    Tunnel <-->|SSH -L :18101| Metrics
    Vault <-->|rclone lsjson / about| GDrive
    Colab <-->|Parallel rclone pull/push| GDrive
    Colab <-->|hf_transfer / aria2c| HF
```

### Core Design Decisions

1. **Decoupled Control Plane vs. Ephemeral Compute**
   Colab VMs are ephemeral and expensive to leave idle, whereas a small VPS costs only a few dollars per month. Keeping the web UI, SQLite state, API gateway, media gallery, and auth layer on the VPS gives you a stable HTTPS endpoint (`https://colabby.example.com/v1`) even when zero GPUs are running.

2. **Single-Worker Stateful Process (`uvicorn --workers 1`) + SQLite WAL**
   Colabby deliberately runs as a single async Uvicorn worker (`scripts/start_prod.sh`) rather than a multi-worker stateless cluster. This keeps in-memory primitives—allocation locks (`_start_lock`, `_autostart_lock`), the single-GPU exclusivity guard, active in-flight inference counters (`_in_flight`), live SSE log fan-out queues, and the OpenSSH `ControlMaster` subprocess—strictly coherent with zero external broker dependencies (no Redis or Celery). All durable metadata (sessions, logs, model catalog, CU history, media jobs, auth users/sessions) is persisted in SQLite with WAL journaling (`data/colabby.db`).

3. **Single-GPU Exclusivity Guard + Concurrent Cheap CPU Prep**
   To prevent accidental double-billing across Colab sessions, `SessionOrchestrator` enforces at most **one** active GPU session (`llm` or `media`) at any time. Switching from an LLM to ComfyUI requires explicit confirmation (`stop_active_llm: true`). Meanwhile, cheap CPU-only `prep` sessions (`~0.07 CU/hr`) can run independently to download and pack 100+ GB models into Google Drive before you rent a high-end GPU.

4. **Multiplexed Self-Healing SSH Tunnel (`ControlMaster`)**
   Instead of exposing public ngrok/Cloudflare ports from inside Colab, Colabby binds remote engines strictly to `127.0.0.1` on the Colab VM and bridges them over a single OpenSSH `ControlMaster` connection (`ssh -N -L` via `colab ssh --proxy-mode`):
   - `127.0.0.1:18100 → remote:8090` (LLM) or `remote:8188` (ComfyUI)
   - `127.0.0.1:18101 → remote:8199` (zero-dependency stdlib Python `/metrics` sidecar reporting live CPU %, RAM, `/content` disk, GPU utilization, temperature, and VRAM)
   - Subsequent remote operations (such as on-demand LoRA downloads or pushing ephemeral weights to Drive) multiplex over the existing ControlMaster socket (`/tmp/cb-ssh-<session>.sock`) with zero tunnel downtime, and the supervisor reconnects automatically on drop.

5. **Allocation Resilience & Colab CLI Gotchas**
   `ColabCliProvider` wraps `google-colab-cli` with hard-earned reliability guards:
   - Strips Rich box formatting and classifies failures into non-retryable **hard stops** (HTTP 401/403/412/429, quota exhaustion, allocation refused) versus retryable transient **capacity errors** (502/503/504, timeouts), applying jittered backoff (`30s → 45s → 60s → 90s → 120s`).
   - Supports ordered **fallback GPU tiers** (e.g., try `G4`, fall back to `A100` or `L4`).
   - Enforces Colab hardware constraints (never passes `--high-mem` on `G4` or `L4`; auto-generates `ed25519` SSH keys since Colab rejects RSA).
   - TTL-caches `colab usage` and `colab sessions` snapshots (15s) to prevent CLI polling storms from multiple browser tabs.

6. **Unified OpenAI + Anthropic Gateway with Scale-from-Zero**
   - Exposes `/v1/models`, `/v1/chat/completions`, `/v1/completions`, and `/v1/images/generations` (backed by ComfyUI).
   - Exposes `/v1/messages` with bidirectional request, response, and SSE streaming translation (`api/colabby/gateway/anthropic_compat.py`) so Anthropic-native clients like **Claude Code** work seamlessly against any Colab-hosted LLM.
   - Optional **Scale-from-Zero (`AUTO_START_ON_REQUEST=1`)**: when no GPU is running, an incoming `/v1` request automatically boots a Colab session in `idle_auto_stop` mode, waits until healthy, serves the request, and lets the Watchdog shut it down after idle timeout.

### Session Lifecycle & Safety Guardrails

Colabby layers **three independent guardrails** to prevent runaway Compute Unit burn:

1. **In-Process Watchdog (`api/colabby/watchdog.py`, 15s loop)**
   - Enforces `idle_timeout_min` (only when `has_in_flight_requests(session_id)` is `False`, so long streaming generations are never cut off).
   - Enforces hard `max_duration_min` and `cu_budget_cap` ceilings.
   - Reconciles SQLite against live `colab sessions` to detect crashed or orphaned VMs.
2. **Detached OS-Level Deadline Kill-Switch (`api/colabby/safety_guard.py`)**
   - When a real GPU session allocates, Colabby spawns a detached process group (`start_new_session=True`): `nohup sh -c "sleep <max_duration+60> && colab stop -s <name>"` with its PID tracked in `/tmp/colabby-deadline-*.pid`.
   - Even if the FastAPI process crashes or is OOM-killed on your VPS, the detached timer still terminates the Colab GPU at its deadline. (The provided `deploy/colabby.service` uses `KillMode=process` specifically so this safety timer survives service restarts.)
3. **Emergency Kill All**
   - Available from the top bar in the UI, `POST /api/sessions/kill-all`, and the `colabby_stop_all` MCP tool. Tears down tunnels, cancels startup tasks, stops all DB-tracked and live Colab sessions, disarms timers, and verifies burn rate drops to `0.00 CU/hr`.

### Engine Runners & Caching Strategy

Each engine runner (`api/colabby/engines/`) generates a self-contained idempotent bash bootstrap script streamed over SSH:

| Engine | Target Models | Key Optimizations |
| :--- | :--- | :--- |
| **`maya`** | EXL3 quantized LLMs (e.g., GLM-5.3-Flash 2.51–4.05 bpw) | Tuned for Colab G4 Blackwell (`sm_120`) with DFlash2 speculative decoding, auto KV tiering (`k8v4` ≤ 131k ctx, `int8` + `--kv-resident 20480` at 262k ctx), and Drive binary caching (`bins/maya-sm120`). |
| **`llamacpp`** | GGUF LLMs (Qwen3, DeepSeek-R1, etc.) | CUDA compute-capability namespaced Drive binary cache (`bins/llamacpp-sm<CC>`), official prebuilt CUDA 12.8 tarball fast-path with Ninja source-build fallback, and automatic KV/Flash-Attn guards for smaller GPUs (e.g., T4). |
| **`vllm`** | FP8 / AWQ / BF16 Hugging Face models | High-throughput OpenAI serving via `vllm serve` with Drive cache restore/save and `hf_transfer`. |
| **`comfyui`** | FLUX.1, Krea-2 (ZH/EN), LTX-Video, Wan 2.1, custom JSON graphs | Parallel `aria2c` Hugging Face weight downloads, on-the-fly HF LoRA installation over multiplexed SSH, preview mode for fast video drafts, and run-once or warm-reuse execution. |

**Google Drive Vault (`api/colabby/drive/vault.py`)**:
- Uses single-pass recursive `rclone lsjson -R --files-only` with 60s TTL caching to track `models/`, `bins/`, and `drafters/`.
- Injects `rclone.conf` into ephemeral Colab VMs via base64 (`chmod 600`, never printed to logs) and runs tuned parallel transfers (`--transfers 8 --multi-thread-streams 8 --drive-chunk-size 128M` for pulls).
- Evicts stale models from `/content/models/*` before downloading so 100+ GB models fit on Colab's ephemeral disk.

### Security & VPS Auth Model

Authentication is **automatically enforced** (`Settings.auth_enforced == True`) whenever **any** of these is true:
- `COLABBY_REQUIRE_AUTH=1`
- `COLABBY_PUBLIC_URL` is set (non-empty)
- `COLABBY_HOST` is not a loopback address (`127.0.0.1`, `localhost`, `::1`)

When enforced, every `/api/*` and `/v1/*` endpoint (except `/api/health` and `/api/auth/*`) requires either:
1. **Browser Owner Session Cookie (`colabby_session`)**: On first visit, `/api/auth/register` lets you create the single owner account (passwords hashed with stdlib `hashlib.scrypt`, `N=16384, r=8, p=1`, with constant-time comparison and dummy scrypt work on unknown usernames). **Registration permanently locks as soon as the first user is created.** Session tokens are stored as SHA-256 hashes in SQLite and sent in `HttpOnly`, `SameSite=Lax`, `Secure` (under HTTPS) cookies. Login and registration are protected by a sliding-window per-IP rate limiter honoring `CF-Connecting-IP` and `X-Forwarded-For`.
2. **Programmatic API Key (`COLABBY_API_KEY`)**: Accepted via `Authorization: Bearer <key>`, `x-api-key: <key>`, or `?api_key=<key>` with constant-time comparison (`hmac.compare_digest`). Fails closed if `COLABBY_API_KEY` is empty.

---

## Deploying on a Linux VPS

These instructions target a fresh **Ubuntu 22.04 / 24.04** or **Debian 12** VPS (1–2 vCPU, 1–2 GB RAM, 20+ GB disk).

### 1. VPS Prerequisites

Install system dependencies, Python 3.11, Node.js (for building the Web UI, and optionally `>= 24.22.3` if you want DeepSeek Harness), `rclone`, and `uv`:

```bash
sudo apt-get update
sudo apt-get install -y git curl openssh-client build-essential

# Python 3.11 (on Ubuntu 24.04, add deadsnakes PPA if python3.11 is not in default repos)
sudo apt-get install -y python3.11 python3.11-venv python3-pip

# Create a dedicated non-root user
sudo useradd -m -s /bin/bash colabby
sudo mkdir -p /opt/colabby
sudo chown colabby:colabby /opt/colabby

# Install rclone (for Google Drive Vault)
curl -fsSL https://rclone.org/install.sh | sudo bash
```

Switch to the `colabby` user and install `uv` + `google-colab-cli` + Node.js (via `fnm`):

```bash
sudo -iu colabby

# Install uv and google-colab-cli (installs to ~/.local/bin/colab)
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv tool install google-colab-cli

# Install Node.js (24.22.3 builds the web UI and also satisfies DeepSeek Harness >= 24.22.2)
curl -fsSL https://fnm.vercel.app/install | bash
export PATH="$HOME/.local/share/fnm:$PATH"
eval "$(fnm env)"
fnm install 24.22.3
fnm default 24.22.3

# Optional: install DeepSeek Harness CLI
npm install -g @deepseek-ai/dsh
```

### 2. Install Colabby & Build Web UI

Still logged in as the `colabby` user:

```bash
git clone https://github.com/ningboguy/colabby.git /opt/colabby
cd /opt/colabby

# Create Python 3.11 virtualenv and install backend dependencies
python3.11 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt

# Build the React/Vite Web UI into web/dist/
npm --prefix web ci
npm --prefix web run build

# Initialize .env and data/
venv/bin/python3 scripts/init_env.py
```

### 3. Authenticate Google Colab & Google Drive (Headless VPS)

Because a VPS has no local browser, complete the two one-time OAuth flows cleanly:

1. **Google Colab CLI (`google-colab-cli`)**:
   ```bash
   ~/.local/bin/colab login
   ```
   Follow the printed Google OAuth URL in your local browser (or use SSH port forwarding `ssh -L <port>:127.0.0.1:<port> colabby@<vps-ip>` if the CLI opens a localhost callback). Verify with:
   ```bash
   ~/.local/bin/colab usage
   ~/.local/bin/colab sessions
   ```

2. **SSH Key for Colab (`ed25519` — required, Colab rejects RSA)**:
   ```bash
   ssh-keygen -t ed25519 -N "" -C "colabby-vps" -f ~/.ssh/id_ed25519_colab
   ```
   *(Colabby also auto-generates this key on first real run if missing.)*

3. **Google Drive via `rclone` (optional, recommended for large models & cached binaries)**:
   On a headless VPS, run `rclone authorize "drive"` on your local laptop (which has a browser), copy the resulting token JSON, and paste it when running `rclone config` on the VPS to create a Google Drive remote named `gdrive`. Verify with:
   ```bash
   rclone about gdrive: --json
   ```

### 4. Configure `.env` for Production

Generate a strong random API key:

```bash
python3 -c 'import secrets; print("sk-colabby-" + secrets.token_urlsafe(32))'
```

Edit `/opt/colabby/.env`:

```dotenv
# Bind to loopback behind your HTTPS reverse proxy
COLABBY_HOST=127.0.0.1
COLABBY_PORT=8788
COLABBY_PUBLIC_URL=https://colabby.example.com

# Strong random API key for /v1/* and MCP clients; enforce auth everywhere
COLABBY_API_KEY=sk-colabby-REPLACE_WITH_RANDOM_SECRET
COLABBY_REQUIRE_AUTH=1
COLABBY_SESSION_TTL_DAYS=30
COLABBY_MAX_UPLOAD_MB=25

# Start with 0 to verify VPS + HTTPS + Auth safely, then flip to 1 for real GPUs
GPU_REAL_ENABLED=1

# Optional: auto-boot a GPU on incoming /v1 requests when offline
AUTO_START_ON_REQUEST=0

# Optional: Hugging Face token for gated models (e.g., FLUX.1-dev) and faster downloads
HF_TOKEN=

# Tool paths (defaults match the setup above)
COLAB_BIN=~/.local/bin/colab
COLAB_SSH_KEY=~/.ssh/id_ed25519_colab
RCLONE_BIN=rclone
RCLONE_REMOTE=gdrive
RCLONE_ROOT=Colabby

# Safety guardrails
DEFAULT_IDLE_TIMEOUT_MIN=30
DEFAULT_MAX_DURATION_MIN=180
DEFAULT_CU_BUDGET_CAP=25.0

# Loopback SSH tunnel ports
TUNNEL_LOCAL_PORT=18100
REMOTE_LLM_PORT=8090

# Optional: DeepSeek Harness public URL if exposed behind a reverse proxy
# COLABBY_DSH_PUBLIC_URL=https://dsh.example.com
```

Lock down `.env` permissions:

```bash
chmod 600 /opt/colabby/.env
```

### 5. Run Under `systemd`

Copy and enable the unit template from [deploy/colabby.service](deploy/colabby.service):

```bash
sudo cp /opt/colabby/deploy/colabby.service /etc/systemd/system/colabby.service
sudo systemctl daemon-reload
sudo systemctl enable --now colabby
sudo systemctl status colabby
```

View live logs:

```bash
journalctl -u colabby -f
```

> **Note**: `scripts/start_prod.sh` runs Uvicorn with `--workers 1 --proxy-headers --forwarded-allow-ips "127.0.0.1,::1"`. Always keep `--workers 1` so in-memory tunnel handles, watchdog loops, and SSE log streams stay single-homed.

### 6. Put Behind HTTPS (Caddy, Nginx, or Cloudflare Tunnel)

Never expose port `8788` directly to the public internet without TLS. Pick one of the three options below:

- **Option A — Caddy (easiest automatic Let's Encrypt HTTPS)**:
  Use [deploy/Caddyfile.example](deploy/Caddyfile.example), replace `colabby.example.com` with your domain, and reload Caddy (`sudo systemctl reload caddy`). Note `flush_interval -1` so SSE logs and streaming LLM tokens flush immediately.
- **Option B — Nginx + Certbot**:
  Use [deploy/nginx.conf.example](deploy/nginx.conf.example) with `proxy_buffering off;` and `proxy_read_timeout 600s;`.
- **Option C — Cloudflare Tunnel (`cloudflared`)**:
  Point a tunnel ingress rule for `colabby.example.com` straight to `http://127.0.0.1:8788`—no inbound firewall ports required. Colabby's `AuthRateLimiter` automatically honors `CF-Connecting-IP`, and `issue_session_cookie` detects `X-Forwarded-Proto: https` and `COLABBY_PUBLIC_URL=https://...` to set `Secure` cookies.

### 7. First-Time Owner Sign-Up & Verification

1. Check health:
   ```bash
   curl -s https://colabby.example.com/api/health
   # {"ok": true, "mode": "real", "gpu_real_enabled": true}
   ```
2. Open `https://colabby.example.com` in your browser **immediately after starting the service** and create your owner username and password (min 8 characters). Registration locks permanently as soon as that account is created.
3. Open **Dashboard → Environment Doctor** to verify `python3.11`, `google-colab-cli`, `ssh-ed25519-key`, `rclone-drive`, and optional `HF_TOKEN` / `dsh` checks are green.
4. *(If you ever need to reset the owner account, stop `colabby`, delete rows from the `auth_users` and `auth_sessions` tables in `data/colabby.db`, and restart.)*

---

## Client Integrations

Once a GPU model is running (or with `AUTO_START_ON_REQUEST=1` enabled), point any compatible client at your VPS:

### OpenAI-Compatible SDK / CLI

```bash
export OPENAI_BASE_URL="https://colabby.example.com/v1"
export OPENAI_API_KEY="sk-colabby-YOUR_KEY"

curl -s "$OPENAI_BASE_URL/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{"model":"qwen3-32b-q4km","messages":[{"role":"user","content":"Hello!"}]}'
```

### Anthropic-Compatible / Claude Code

```bash
ANTHROPIC_BASE_URL="https://colabby.example.com" \
ANTHROPIC_AUTH_TOKEN="sk-colabby-YOUR_KEY" \
ANTHROPIC_MODEL="qwen3-coder-30b-a3b-q4km" \
claude
```

### OpenAI-Compatible Image Generation (`/v1/images/generations`)

```bash
curl -s "https://colabby.example.com/v1/images/generations" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-colabby-YOUR_KEY" \
  -d '{"model":"flux-schnell","prompt":"A minimalist lighthouse at dusk, cinematic lighting","size":"1024x1024"}'
```

### DeepSeek Harness (`dsh`)

Open **Harness & Clients** in Colabby and click **Sync dsh Profile** to idempotently merge the `colabby` provider into `~/.dsh/profiles/web/cordis.patch.yml`. You can also launch `dsh web` directly from the UI.

### MCP Server (`colabby.harness.mcp_server`)

Colabby ships a zero-dependency stdio JSON-RPC 2.0 MCP server so AI agents can start/stop GPUs, check CU balance, inspect Drive cache, or generate images/videos:

```json
{
  "mcpServers": {
    "colabby": {
      "command": "/opt/colabby/venv/bin/python3",
      "args": ["-m", "colabby.harness.mcp_server"],
      "env": {
        "PYTHONPATH": "/opt/colabby/api",
        "COLABBY_URL": "https://colabby.example.com",
        "COLABBY_API_KEY": "sk-colabby-YOUR_KEY"
      }
    }
  }
}
```

Exposed MCP tools: `colabby_status`, `colabby_list_models`, `colabby_start_model`, `colabby_set_lifecycle`, `colabby_stop_all`, `colabby_drive_status`, `colabby_list_media_workflows`, `colabby_generate_media`, `colabby_list_media_jobs`.

---

## Local Development (Mock Mode — 0 CU)

To run locally without spending any Colab Compute Units:

```bash
# 1. Create virtualenv & install dependencies
python3.11 -m venv venv
source venv/bin/activate
python3 -m pip install -r requirements.txt -r requirements-dev.txt

# 2. Initialize .env (GPU_REAL_ENABLED=0 by default) and data/
venv/bin/python3 scripts/init_env.py

# 3. Build the Web UI
npm --prefix web install
npm --prefix web run build

# 4. Start Colabby with auto-reload at http://127.0.0.1:8788
./scripts/dev.sh
```

---

## Built-in Model Catalog & Media Workflows

Built-in models are seeded from [catalog/models.yaml](catalog/models.yaml), and you can also inspect & add any custom Hugging Face GGUF / vLLM / ComfyUI repo directly from the **Models** page.

| Category | Built-in Models | Engine | Recommended GPU |
| :--- | :--- | :--- | :--- |
| **Frontier EXL3 + DFlash2** | GLM-5.3-Flash Uncensored (`2.51`, `3.05`, `4.05` bpw) | `maya` | `G4` (96 GB) |
| **GGUF LLMs** | Qwen3 32B, DeepSeek-R1-Distill-Qwen-32B, Qwen3-Coder 30B-A3B MoE | `llamacpp` | `L4` (24 GB) |
| **FP8 High-Throughput** | Qwen3 32B FP8 | `vllm` | `G4` / `A100` |
| **Image Studio** | FLUX.1-schnell FP8, FLUX.1-dev FP8, Krea-2 Turbo & Raw FP8 (ZH/EN + LoRAs) | `comfyui` | `L4` / `A100` / `G4` |
| **Video Studio** | LTX-Video 2B (T2V / I2V), Wan 2.1 T2V 1.3B, Wan 2.1 I2V 14B FP8 | `comfyui` | `L4` / `A100` / `G4` |

---

## Environment Configuration Reference

See [.env.example](.env.example) for the complete template:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `COLABBY_HOST` / `COLABBY_PORT` | `127.0.0.1` / `8788` | Uvicorn bind host & port (keep `127.0.0.1` behind a reverse proxy). |
| `COLABBY_PUBLIC_URL` | *(empty)* | Public HTTPS origin (e.g., `https://colabby.example.com`). Automatically enables auth and rewrites client snippets. |
| `COLABBY_API_KEY` | `sk-colabby-local` | Bearer / `x-api-key` secret for `/v1/*` and MCP. **Change on any VPS.** |
| `COLABBY_REQUIRE_AUTH` | `0` | Force authentication even on loopback. |
| `COLABBY_SESSION_TTL_DAYS` | `30` | Browser session cookie lifetime in days. |
| `COLABBY_MAX_UPLOAD_MB` | `25` | Max upload size for Image-to-Image / Image-to-Video reference inputs. |
| `GPU_REAL_ENABLED` | `0` | `0` = safe offline mock mode (0 CU); `1` = real `google-colab-cli` & `rclone`. |
| `AUTO_START_ON_REQUEST` | `0` | Scale-from-zero: auto-boot a GPU on incoming `/v1` inference requests. |
| `HF_TOKEN` | *(empty)* | Optional Hugging Face token for gated repos (e.g., `FLUX.1-dev`) and higher download rate limits. |
| `DEFAULT_IDLE_TIMEOUT_MIN` | `30` | Default idle auto-stop timeout (minutes). |
| `DEFAULT_MAX_DURATION_MIN` | `180` | Hard runtime ceiling (minutes) enforced by both Watchdog and detached kill-switch. |
| `DEFAULT_CU_BUDGET_CAP` | `25.0` | Hard estimated Compute Unit cap per session. |
| `TUNNEL_LOCAL_PORT` | `18100` | Local loopback port for forwarded engine traffic (`+1` used for telemetry sidecar). |
| `REMOTE_LLM_PORT` | `8090` | Remote loopback port on Colab VM for LLM engines (`8188` for ComfyUI). |

---

## Running Tests & Checks

```bash
source venv/bin/activate
python3 -m pytest tests/ -v
python3 -m mypy api/colabby
python3 -m black --check api tests scripts
npm --prefix web run typecheck && npm --prefix web run build
```

## License

MIT — see [LICENSE](LICENSE).
