# Colabby

Local-first Google Colab GPU control plane for serving local LLMs (`Project Maya`, `llama.cpp`, `vLLM`), caching models & binaries to a 2 TB Google Drive Vault via `rclone`, enforcing keep-running / idle-auto-stop / CU budget guardrails, and integrating with **DeepSeek Harness (`dsh`)**.

> **Safe by default**: `GPU_REAL_ENABLED=0` runs Colabby in mock mode (`0.00 CU/hr`) until you explicitly enable real Colab sessions.

---

## 1. Quick Start (Local Mock Mode — 0 CU)

```bash
# 1. Initialize .env and data/
venv/bin/python3 scripts/init_env.py

# 2. Build the Web UI
npm --prefix web install
npm --prefix web run build

# 3. Start Colabby (http://127.0.0.1:8788)
./scripts/dev.sh
```

---

## 2. Connecting Real Google Colab, 2 TB Drive & DeepSeek Harness

1. **Install & log in to `google-colab-cli`**:
   ```bash
   uv tool install google-colab-cli
   ~/.local/bin/colab usage
   ```
2. **Install & configure `rclone` for your 2 TB Google Drive**:
   ```bash
   brew install rclone
   rclone config   # Create a Google Drive remote named "gdrive"
   rclone about gdrive: --json
   ```
3. **Node.js `>= 24.22.3` for DeepSeek Harness (`dsh`)**:
   ```bash
   fnm install 24.22.3 && fnm use 24.22.3
   npm install -g @deepseek-ai/dsh
   ```
   Then open **Harness & Clients** in Colabby and click **Sync dsh Profile** to register `http://127.0.0.1:8788/v1` in `~/.dsh/profiles/web/cordis.patch.yml`.
4. **Enable Real Colab GPUs**:
   Set `GPU_REAL_ENABLED=1` in `.env` (and optionally `HF_TOKEN=hf_...` for gated models like `FLUX.1-dev`, `AUTO_START_ON_REQUEST=1` for scale-from-zero auto-boot, or `COLABBY_REQUIRE_AUTH=1` to require `COLABBY_API_KEY` on loopback) and restart `./scripts/dev.sh`.

---

## 3. Running Tests & Checks

```bash
source venv/bin/activate
python3 -m pytest tests/ -v
python3 -m mypy api/colabby
python3 -m black --check api tests scripts
npm --prefix web run typecheck && npm --prefix web run build
```
