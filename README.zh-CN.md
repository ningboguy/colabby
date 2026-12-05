# Colabby

[English](README.md) | **简体中文**

自托管的 Google Colab GPU 控制平面，用于按需托管开源大语言模型（`Project Maya`、`llama.cpp`、`vLLM`）以及图像/视频生成工作流（`ComfyUI`），通过 `rclone` 将模型权重与预编译 CUDA 二进制缓存至 Google Drive，并对外提供统一的 **OpenAI + Anthropic API 网关**与严格的 Compute Unit（CU）成本保护机制。

专为轻量级 **Linux VPS**（1–2 vCPU、1–2 GB 内存、无需 GPU）24/7 常驻运行而设计：VPS 作为常驻控制平面，按需拉起临时的 Google Colab GPU（`T4`、`L4`、`A100`、`G4` Blackwell 96 GB），并在空闲或触发预算上限时自动关停释放算力。

> **默认安全模式**：`GPU_REAL_ENABLED=0` 会以零 CU 消耗的模拟模式（`0.00 CU/hr`）启动 Colabby，内置进程内模拟 LLM、ComfyUI 与监控指标服务，方便你在实际消耗任何 Colab 配额之前，完整验证 VPS 部署、HTTPS 反向代理和登录鉴权流程。

---

## 目录

- [架构与核心设计](#架构与核心设计)
  - [整体拓扑架构](#整体拓扑架构)
  - [核心设计决策](#核心设计决策)
  - [会话生命周期与三层安全防护](#会话生命周期与三层安全防护)
  - [推理引擎与缓存策略](#推理引擎与缓存策略)
  - [安全与 VPS 鉴权模型](#安全与-vps-鉴权模型)
- [在 Linux VPS 上部署](#在-linux-vps-上部署)
  - [1. 准备 VPS 环境](#1-准备-vps-环境)
  - [2. 安装 Colabby 并构建前端 Web UI](#2-安装-colabby-并构建前端-web-ui)
  - [3. 在无桌面 VPS 上完成 Google Colab 与 Google Drive 认证](#3-在无桌面-vps-上完成-google-colab-与-google-drive-认证)
  - [4. 配置生产环境 `.env`](#4-配置生产环境-env)
  - [5. 使用 `systemd` 托管运行](#5-使用-systemd-托管运行)
  - [6. 配置 HTTPS 反向代理（Caddy / Nginx / Cloudflare Tunnel）](#6-配置-https-反向代理caddy--nginx--cloudflare-tunnel)
  - [7. 首次注册管理员账号并验证](#7-首次注册管理员账号并验证)
- [客户端接入（OpenAI、Anthropic、Claude Code、dsh、MCP）](#客户端接入)
- [本地开发与零 CU 模拟模式](#本地开发与零-cu-模拟模式)
- [内置模型目录与媒体工作流](#内置模型目录与媒体工作流)
- [环境变量配置参考](#环境变量配置参考)
- [测试与代码检查](#测试与代码检查)

---

## 架构与核心设计

### 整体拓扑架构

Colabby 将**常驻控制平面**（你的 VPS）、**按需临时 GPU 算力平面**（Google Colab）与**持久化制品仓库**（Google Drive Vault）清晰解耦：

```mermaid
flowchart LR
    subgraph Clients["外部客户端与浏览器"]
        UI["浏览器控制台 (React + Vite)"]
        OAI["OpenAI / Claude Code / dsh / MCP"]
    end

    subgraph VPS["常驻 VPS (1-2 vCPU, 无需 GPU)"]
        Proxy["HTTPS 反向代理 (Caddy / Nginx / CF Tunnel)"]
        subgraph App["Colabby 控制平面 (FastAPI, --workers 1)"]
            Auth["鉴权层 (Cookie + API Key + 速率限制)"]
            GW["统一网关 (/v1 OpenAI + Anthropic + 图像生成)"]
            Orch["会话编排器 & 媒体任务队列"]
            WD["Watchdog (15s) + 独立进程超时熔断"]
            DB[("SQLite WAL (data/colabby.db)")]
            Vault["Drive 缓存仓库管理 (rclone)"]
            Tunnel["自愈式 SSH ControlMaster 隧道"]
        end
    end

    subgraph Colab["临时 Google Colab 虚拟机 (T4 / L4 / A100 / G4 / CPU)"]
        Engine["推理服务 (Maya / llama-server / vLLM / ComfyUI) :8090 或 :8188"]
        Metrics["零依赖监控侧车 :8199"]
    end

    GDrive[("Google Drive 仓库 (模型权重 + CUDA 二进制 + Drafter)")]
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
    Colab <-->|多线程 rclone 拉取/推送| GDrive
    Colab <-->|hf_transfer / aria2c| HF
```

### 核心设计决策

1. **控制平面与临时算力平面解耦**
   Colab GPU 实例是临时的且空闲计费成本高，而一台小型 VPS 每月仅需几美元。将 Web UI、SQLite 元数据、API 网关、媒体作品库和鉴权层常驻在 VPS 上，即使当前没有运行任何 GPU，你依然拥有稳定的 HTTPS 入口（如 `https://colabby.example.com/v1`）。

2. **单 Worker 有状态进程（`uvicorn --workers 1`）+ SQLite WAL**
   Colabby 刻意采用单异步 Worker（见 [scripts/start_prod.sh](scripts/start_prod.sh)）而非多进程无状态架构。这样所有内存级协同原语——分配互斥锁（`_start_lock`、`_autostart_lock`）、单 GPU 独占锁、活跃推理请求计数（`_in_flight`）、SSE 实时日志广播队列以及 OpenSSH `ControlMaster` 子进程——都能天然保持一致，无需引入 Redis 或 Celery 等额外中间件。所有持久化状态（会话记录、日志、模型目录、CU 历史、媒体任务、用户与登录会话）统一保存在开启 WAL 模式的 SQLite 数据库（`data/colabby.db`）中。

3. **单 GPU 独占保护 + 低成本 CPU 预热并发**
   为避免同时开多个 Colab GPU 导致双倍计费，`SessionOrchestrator` 严格限制同一时间最多仅允许运行**一个** GPU 会话（`llm` 或 `media`）。在 LLM 运行时提交 ComfyUI 任务需要显式确认停掉当前 LLM（`stop_active_llm: true`）。同时，低消耗的纯 CPU `prep` 预热会话（约 `0.07 CU/hr`）可以独立运行，提前把 100+ GB 的大模型下载并打包缓存进 Google Drive，再租用昂贵的 G4 GPU 秒速恢复启动。

4. **多路复用自愈 SSH 隧道（`ControlMaster`）**
   Colabby 不在 Colab 内暴露任何公网 ngrok/Tunnel 端口，而是让远端推理引擎严格监听 Colab 本地回环 `127.0.0.1`，并通过一条带 OpenSSH `ControlMaster` 复用的 `ssh -N -L` 隧道（经由 `colab ssh --proxy-mode`）安全回传至 VPS：
   - `127.0.0.1:18100 → remote:8090`（LLM）或 `remote:8188`（ComfyUI）
   - `127.0.0.1:18101 → remote:8199`（零依赖 Python 标准库 `/metrics` 监控侧车，实时采集远端 CPU%、内存、`/content` 磁盘、GPU 利用率、温度和显存占用）
   - 后续的远端控制命令（如按需下载 LoRA、将临时权重回推 Google Drive）直接复用现有的 ControlMaster 套接字（`/tmp/cb-ssh-<session>.sock`），隧道零中断；若网络抖动断线，守护协程每 3 秒自动重连。

5. **算力分配容错与 Colab CLI 避坑封装**
   `ColabCliProvider` 针对 `google-colab-cli` 实战中的常见问题做了完整封装：
   - 自动清洗 Rich 终端边框字符，将失败精确划分为**不可重试硬错误**（HTTP 401/403/412/429、配额不足、分配被拒）与**可重试容量抖动**（502/503/504、超时），后者按带随机抖动的指数退避（`30s → 45s → 60s → 90s → 120s`）重试。
   - 支持按优先级配置**回退 GPU 梯队**（例如优先申请 `G4`，不可用时自动降级到 `A100` 或 `L4`）。
   - 自动遵循 Colab 硬件限制（不在 `G4`/`L4` 上传递 `--high-mem`；由于 Colab 拒绝 RSA 密钥，自动生成 `ed25519` SSH 密钥）。
   - 对 `colab usage` 和 `colab sessions` 查询实施 15 秒 TTL 缓存，防止多浏览器标签页触发 CLI 轮询风暴。

6. **统一 OpenAI + Anthropic 协议网关与按需冷启动（Scale-from-Zero）**
   - 原生提供 `/v1/models`、`/v1/chat/completions`、`/v1/completions` 以及 `/v1/images/generations`（底层调度 ComfyUI）。
   - 提供 `/v1/messages` 并内置请求、非流式响应及 SSE 流式事件的双向转换（`api/colabby/gateway/anthropic_compat.py`），让 **Claude Code** 等 Anthropic 原生客户端直接无缝对接 Colab 上托管的任意开源 LLM。
   - 可选开启 **Scale-from-Zero（`AUTO_START_ON_REQUEST=1`）**：当没有活跃 GPU 时，收到 `/v1` 推理请求会自动以 `idle_auto_stop` 模式拉起 GPU，等待就绪并完成响应，随后在空闲超时后由 Watchdog 自动关停。

### 会话生命周期与三层安全防护

Colabby 通过**三道相互独立的防线**防止 GPU 忘记关闭造成 CU 失控：

1. **进程内 Watchdog（`api/colabby/watchdog.py`，每 15 秒巡检）**
   - 执行空闲自动关停（`idle_timeout_min`），且仅在 `has_in_flight_requests(session_id)` 为 `False` 时触发，绝不误杀正在流式输出的请求。
   - 执行硬性最长运行时间（`max_duration_min`）与单会话 CU 预算上限（`cu_budget_cap`）。
   - 对比 SQLite 与实时 `colab sessions` 状态，自动清理或同步孤儿实例。
2. **操作系统级独立超时熔断进程（`api/colabby/safety_guard.py`）**
   - 每次成功分配真实 GPU 会话后，Colabby 会在独立会话组（`start_new_session=True`）中拉起兜底定时进程：`nohup sh -c "sleep <max_duration+60> && colab stop -s <name>"`，并将 PID 记录在 `/tmp/colabby-deadline-*.pid`。
   - 即使 VPS 上的 FastAPI 主进程崩溃或被 OOM 杀掉，独立的定时器仍会在到期时强制执行 `colab stop` 释放 GPU。（配套的 [deploy/colabby.service](deploy/colabby.service) 专门配置了 `KillMode=process`，确保服务重启时不会误杀该兜底定时器。）
3. **一键紧急全停（Emergency Kill All）**
   - 可从 Web 顶部栏、`POST /api/sessions/kill-all` 或 MCP 工具 `colabby_stop_all` 一键触发：立即断开隧道、取消启动任务、停掉数据库及 Colab 账号下全部活跃会话、解除定时器，并校验计费速率归零（`0.00 CU/hr`）。

### 推理引擎与缓存策略

每个引擎适配器（`api/colabby/engines/`）都会生成自包含、幂等的远端 Bash 启动脚本并通过 SSH 流式执行：

| 引擎 | 适用模型 | 核心工程优化 |
| :--- | :--- | :--- |
| **`maya`** | EXL3 量化大模型（如 GLM-5.3-Flash 2.51–4.05 bpw） | 针对 Colab G4 Blackwell（`sm_120`）深度调优，启用 DFlash2 投机解码、按上下文自动切换 KV 量化（≤131k 用 `k8v4`，262k 用 `int8` + `--kv-resident 20480`），并将编译产物缓存至 Drive（`bins/maya-sm120`）。 |
| **`llamacpp`** | GGUF 格式 LLM（Qwen3、DeepSeek-R1 等） | 按 CUDA 算力架构隔离的 Drive 二进制缓存（`bins/llamacpp-sm<CC>`）；优先下载官方 CUDA 12.8 预编译包，失败时回退到受内存/CPU 核数保护的 Ninja 源码编译；在 T4 等小显存/旧架构 GPU 上自动降级 Flash-Attn 与 KV 参数。 |
| **`vllm`** | FP8 / AWQ / BF16 Hugging Face 权重 | 通过 `vllm serve` 提供高吞吐 OpenAI 兼容服务，支持 Drive 缓存恢复/保存与 `hf_transfer` 加速下载。 |
| **`comfyui`** | FLUX.1、Krea-2（中英文）、LTX-Video、Wan 2.1 及自定义 JSON 工作流 | 基于 `aria2c` 的并行 Hugging Face 权重下载、经由复用 SSH 通道动态安装 Hugging Face LoRA、视频快速预览模式（`preview_mode`），支持“跑完即停（Run-Once）”或“保持热实例复用”。 |

**Google Drive 缓存仓库（`api/colabby/drive/vault.py`）**：
- 使用单次递归 `rclone lsjson -R --files-only` 搭配 60 秒 TTL 缓存管理 `models/`、`bins/` 与 `drafters/` 目录。
- 通过 Base64 安全注入 `rclone.conf` 到临时 Colab 虚拟机（`chmod 600`，绝不写入日志），并以高并发参数拉取（`--transfers 8 --multi-thread-streams 8 --drive-chunk-size 128M`）。
- 拉取新模型前自动清理 Colab 临时磁盘 `/content/models/*` 中的旧模型，确保 100+ GB 权重顺利落盘。

### 安全与 VPS 鉴权模型

满足以下**任意**条件时，Colabby 会自动强制启用鉴权（`Settings.auth_enforced == True`）：
- 设置 `COLABBY_REQUIRE_AUTH=1`
- 设置了非空的 `COLABBY_PUBLIC_URL`
- `COLABBY_HOST` 绑定到非本机回环地址（非 `127.0.0.1`、`localhost`、`::1`）

启用鉴权后，除 `/api/health` 与 `/api/auth/*` 外的所有 `/api/*` 与 `/v1/*` 接口均受保护，支持两种凭证：
1. **浏览器管理员 Session Cookie（`colabby_session`）**：首次访问时通过 `/api/auth/register` 创建唯一管理员账号（密码使用 Python 标准库 `hashlib.scrypt`，`N=16384, r=8, p=1` 加随机盐哈希，并在用户名不存在时执行等时伪计算以防时序侧信道）。**首个账号创建后，注册接口将永久关闭。** Session Token 经 SHA-256 哈希后存入 SQLite，浏览器侧采用 `HttpOnly`、`SameSite=Lax`，在 HTTPS 或 `X-Forwarded-Proto: https` 下自动启用 `Secure`。登录与注册接口内置滑动窗口按 IP 限流器（自动识别 `CF-Connecting-IP` 和 `X-Forwarded-For`）。
2. **程序化 API Key（`COLABBY_API_KEY`）**：支持 `Authorization: Bearer <key>`、`x-api-key: <key>` 或 `?api_key=<key>`，使用恒定时间比对（`hmac.compare_digest`）；若 `COLABBY_API_KEY` 为空则严格拒绝（Fail-Closed）。

---

## 在 Linux VPS 上部署

以下步骤适用于全新 **Ubuntu 22.04 / 24.04** 或 **Debian 12** VPS（推荐 1–2 vCPU、1–2 GB 内存、20+ GB 磁盘）。

### 1. 准备 VPS 环境

安装系统依赖、Python 3.11、Node.js（用于构建前端 Web UI，如需 DeepSeek Harness 则需 `>= 24.22.3`）、`rclone` 和 `uv`：

```bash
sudo apt-get update
sudo apt-get install -y git curl openssh-client build-essential

# 安装 Python 3.11（Ubuntu 24.04 若默认源无 3.11 可先添加 deadsnakes PPA）
sudo apt-get install -y python3.11 python3.11-venv python3-pip

# 创建专用非 root 运行用户
sudo useradd -m -s /bin/bash colabby
sudo mkdir -p /opt/colabby
sudo chown colabby:colabby /opt/colabby

# 安装 rclone（用于 Google Drive 缓存仓库）
curl -fsSL https://rclone.org/install.sh | sudo bash
```

切换到 `colabby` 用户，安装 `uv`、`google-colab-cli` 以及 Node.js（通过 `fnm`）：

```bash
sudo -iu colabby

# 安装 uv 与 google-colab-cli（安装路径为 ~/.local/bin/colab）
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv tool install google-colab-cli

# 安装 Node.js（24.22.3 既可构建前端，也满足 DeepSeek Harness >= 24.22.2 要求）
curl -fsSL https://fnm.vercel.app/install | bash
export PATH="$HOME/.local/share/fnm:$PATH"
eval "$(fnm env)"
fnm install 24.22.3
fnm default 24.22.3

# 可选：全局安装 DeepSeek Harness CLI
npm install -g @deepseek-ai/dsh
```

### 2. 安装 Colabby 并构建前端 Web UI

保持在 `colabby` 用户下执行：

```bash
git clone https://github.com/ningboguy/colabby.git /opt/colabby
cd /opt/colabby

# 创建 Python 3.11 虚拟环境并安装后端依赖
python3.11 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt

# 构建 React/Vite 前端静态资源到 web/dist/
npm --prefix web ci
npm --prefix web run build

# 初始化 .env 与 data/ 目录
venv/bin/python3 scripts/init_env.py
```

### 3. 在无桌面 VPS 上完成 Google Colab 与 Google Drive 认证

VPS 通常没有本地图形浏览器，可通过以下方式完成一次性 OAuth 授权：

1. **登录 Google Colab CLI（`google-colab-cli`）**：
   ```bash
   ~/.local/bin/colab login
   ```
   在本地电脑浏览器中打开终端输出的 Google OAuth 链接完成授权（如果 CLI 监听了本地回调端口，可在本地执行 `ssh -L <端口>:127.0.0.1:<端口> colabby@<VPS_IP>` 进行端口转发）。完成后验证：
   ```bash
   ~/.local/bin/colab usage
   ~/.local/bin/colab sessions
   ```

2. **生成 Colab 专用 `ed25519` SSH 密钥（必需，Colab 不支持 RSA）**：
   ```bash
   ssh-keygen -t ed25519 -N "" -C "colabby-vps" -f ~/.ssh/id_ed25519_colab
   ```
   *（若未提前生成，Colabby 首次启动真实会话时也会自动创建。）*

3. **配置 `rclone` 连接 Google Drive（可选，强烈建议用于大模型与编译缓存）**：
   在有浏览器的本地电脑运行 `rclone authorize "drive"` 获取授权 token JSON，然后在 VPS 上执行 `rclone config`，创建一个名为 `gdrive` 的 Google Drive remote 并粘贴该 token。验证：
   ```bash
   rclone about gdrive: --json
   ```

### 4. 配置生产环境 `.env`

先生成一个高强度随机 API Key：

```bash
python3 -c 'import secrets; print("sk-colabby-" + secrets.token_urlsafe(32))'
```

编辑 `/opt/colabby/.env`：

```dotenv
# 仅监听本机回环，由前方的 HTTPS 反向代理对外暴露
COLABBY_HOST=127.0.0.1
COLABBY_PORT=8788
COLABBY_PUBLIC_URL=https://colabby.example.com

# 用于 /v1/* 与 MCP 的强随机 API Key，并强制开启全站鉴权
COLABBY_API_KEY=sk-colabby-请替换为随机密钥
COLABBY_REQUIRE_AUTH=1
COLABBY_SESSION_TTL_DAYS=30
COLABBY_MAX_UPLOAD_MB=25

# 建议先设为 0 验证 VPS + HTTPS + 登录鉴权无误，再改为 1 开启真实 GPU
GPU_REAL_ENABLED=1

# 可选：设为 1 开启按需冷启动（无 GPU 运行时收到 /v1 请求自动开机）
AUTO_START_ON_REQUEST=0

# 可选：Hugging Face Token，用于下载受限模型（如 FLUX.1-dev）并提升限速配额
HF_TOKEN=

# 工具路径（默认与上述安装一致）
COLAB_BIN=~/.local/bin/colab
COLAB_SSH_KEY=~/.ssh/id_ed25519_colab
RCLONE_BIN=rclone
RCLONE_REMOTE=gdrive
RCLONE_ROOT=Colabby

# 成本与时长保护默认值
DEFAULT_IDLE_TIMEOUT_MIN=30
DEFAULT_MAX_DURATION_MIN=180
DEFAULT_CU_BUDGET_CAP=25.0

# 本机 SSH 隧道端口
TUNNEL_LOCAL_PORT=18100
REMOTE_LLM_PORT=8090

# 可选：若同时通过反向代理暴露 DeepSeek Harness Web UI，可设置其公网地址
# COLABBY_DSH_PUBLIC_URL=https://dsh.example.com
```

收紧 `.env` 文件权限：

```bash
chmod 600 /opt/colabby/.env
```

### 5. 使用 `systemd` 托管运行

复制并启用仓库内置的 [deploy/colabby.service](deploy/colabby.service)：

```bash
sudo cp /opt/colabby/deploy/colabby.service /etc/systemd/system/colabby.service
sudo systemctl daemon-reload
sudo systemctl enable --now colabby
sudo systemctl status colabby
```

查看实时运行日志：

```bash
journalctl -u colabby -f
```

> **注意**：[scripts/start_prod.sh](scripts/start_prod.sh) 使用 `--workers 1 --proxy-headers --forwarded-allow-ips "127.0.0.1,::1"` 启动 Uvicorn。请始终保持 `--workers 1`，以确保 SSH 隧道句柄、Watchdog 循环和 SSE 日志流在同一进程内一致协同。

### 6. 配置 HTTPS 反向代理（Caddy / Nginx / Cloudflare Tunnel）

切勿将 `8788` 端口以明文 HTTP 直接暴露到公网，推荐以下三种方式之一：

- **方案 A — Caddy（最简单，自动申请续签 Let's Encrypt 证书）**：
  参考 [deploy/Caddyfile.example](deploy/Caddyfile.example)，将 `colabby.example.com` 改为你的域名后执行 `sudo systemctl reload caddy`。配置中的 `flush_interval -1` 确保 SSE 日志与 LLM 流式输出实时刷新无缓冲。
- **方案 B — Nginx + Certbot**：
  参考 [deploy/nginx.conf.example](deploy/nginx.conf.example)，保留 `proxy_buffering off;` 与 `proxy_read_timeout 600s;`。
- **方案 C — Cloudflare Tunnel（`cloudflared`）**：
  将域名 `colabby.example.com` 的 Tunnel 规则直接指向 `http://127.0.0.1:8788`，VPS 甚至无需开放任何公网入站端口。Colabby 的速率限制器会自动识别 `CF-Connecting-IP`，Cookie 签发逻辑会自动识别 `X-Forwarded-Proto: https` 与 `COLABBY_PUBLIC_URL=https://...` 并设置 `Secure` 属性。

### 7. 首次注册管理员账号并验证

1. 验证健康检查接口：
   ```bash
   curl -s https://colabby.example.com/api/health
   # {"ok": true, "mode": "real", "gpu_real_enabled": true}
   ```
2. **服务启动后立即**在浏览器打开 `https://colabby.example.com`，创建你的管理员用户名和密码（至少 8 位）。该账号创建完成后，注册通道会自动永久锁定。
3. 进入 **Dashboard → Environment Doctor**，确认 `python3.11`、`google-colab-cli`、`ssh-ed25519-key`、`rclone-drive` 以及可选的 `HF_TOKEN` / `dsh` 均为绿色就绪状态。
4. *（如果日后需要重置管理员账号，只需先停止 `colabby` 服务，清空 `data/colabby.db` 中的 `auth_users` 和 `auth_sessions` 表，再重启服务即可重新开放首次注册。）*

---

## 客户端接入

当 GPU 模型处于运行状态（或开启了 `AUTO_START_ON_REQUEST=1`）时，任何兼容客户端都可直接指向你的 VPS：

### OpenAI 兼容 SDK / CLI

```bash
export OPENAI_BASE_URL="https://colabby.example.com/v1"
export OPENAI_API_KEY="sk-colabby-YOUR_KEY"

curl -s "$OPENAI_BASE_URL/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{"model":"qwen3-32b-q4km","messages":[{"role":"user","content":"你好！"}]}'
```

### Anthropic 兼容接口 / Claude Code

```bash
ANTHROPIC_BASE_URL="https://colabby.example.com" \
ANTHROPIC_AUTH_TOKEN="sk-colabby-YOUR_KEY" \
ANTHROPIC_MODEL="qwen3-coder-30b-a3b-q4km" \
claude
```

### OpenAI 兼容图像生成（`/v1/images/generations`）

```bash
curl -s "https://colabby.example.com/v1/images/generations" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-colabby-YOUR_KEY" \
  -d '{"model":"flux-schnell","prompt":"A minimalist lighthouse at dusk, cinematic lighting","size":"1024x1024"}'
```

### DeepSeek Harness（`dsh`）

在 Colabby 控制台打开 **Harness & Clients**，点击 **Sync dsh Profile**，即可将 `colabby` Provider 幂等合并写入 `~/.dsh/profiles/web/cordis.patch.yml`，也支持在界面中一键启动 `dsh web`。

### MCP 服务器（`colabby.harness.mcp_server`）

Colabby 内置零依赖的 stdio JSON-RPC 2.0 MCP 服务，让 AI Agent 可直接启停 GPU、查询 CU 余额、查看 Drive 缓存或生成图片/视频：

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

提供的 MCP 工具包括：`colabby_status`、`colabby_list_models`、`colabby_start_model`、`colabby_set_lifecycle`、`colabby_stop_all`、`colabby_drive_status`、`colabby_list_media_workflows`、`colabby_generate_media`、`colabby_list_media_jobs`。

---

## 本地开发与零 CU 模拟模式

在本地零消耗（0 CU）启动完整前后端用于开发或体验：

```bash
# 1. 创建虚拟环境并安装依赖
python3.11 -m venv venv
source venv/bin/activate
python3 -m pip install -r requirements.txt -r requirements-dev.txt

# 2. 初始化 .env（默认 GPU_REAL_ENABLED=0）与 data/
venv/bin/python3 scripts/init_env.py

# 3. 构建前端 Web UI
npm --prefix web install
npm --prefix web run build

# 4. 启动带热重载的开发服务（http://127.0.0.1:8788）
./scripts/dev.sh
```

---

## 内置模型目录与媒体工作流

默认内置模型定义在 [catalog/models.yaml](catalog/models.yaml)，你也可以在 **Models** 页面直接粘贴任意 Hugging Face 仓库链接，自动识别并添加自定义 GGUF / vLLM / ComfyUI 模型。

| 类别 | 内置模型 | 引擎 | 推荐 GPU |
| :--- | :--- | :--- | :--- |
| **旗舰 EXL3 + DFlash2** | GLM-5.3-Flash Uncensored（`2.51`、`3.05`、`4.05` bpw） | `maya` | `G4`（96 GB） |
| **GGUF 大语言模型** | Qwen3 32B、DeepSeek-R1-Distill-Qwen-32B、Qwen3-Coder 30B-A3B MoE | `llamacpp` | `L4`（24 GB） |
| **FP8 高吞吐推理** | Qwen3 32B FP8 | `vllm` | `G4` / `A100` |
| **图像工作室** | FLUX.1-schnell FP8、FLUX.1-dev FP8、Krea-2 Turbo & Raw FP8（原生中英文 + LoRA） | `comfyui` | `L4` / `A100` / `G4` |
| **视频工作室** | LTX-Video 2B（文生视频/图生视频）、Wan 2.1 T2V 1.3B、Wan 2.1 I2V 14B FP8 | `comfyui` | `L4` / `A100` / `G4` |

---

## 环境变量配置参考

完整模板见 [.env.example](.env.example)：

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `COLABBY_HOST` / `COLABBY_PORT` | `127.0.0.1` / `8788` | Uvicorn 监听地址与端口（反向代理后保持 `127.0.0.1`）。 |
| `COLABBY_PUBLIC_URL` | *（空）* | 对外 HTTPS 域名（如 `https://colabby.example.com`），设置后自动开启鉴权并重写客户端示例 URL。 |
| `COLABBY_API_KEY` | `sk-colabby-local` | `/v1/*` 与 MCP 鉴权密钥。**部署到 VPS 时务必修改为随机强密钥。** |
| `COLABBY_REQUIRE_AUTH` | `0` | 即使仅绑定本机回环也强制要求鉴权。 |
| `COLABBY_SESSION_TTL_DAYS` | `30` | 浏览器登录 Session Cookie 有效期（天）。 |
| `COLABBY_MAX_UPLOAD_MB` | `25` | 图生图/图生视频参考图最大上传体积（MB）。 |
| `GPU_REAL_ENABLED` | `0` | `0` = 安全离线模拟模式（0 CU）；`1` = 启用真实 `google-colab-cli` 与 `rclone`。 |
| `AUTO_START_ON_REQUEST` | `0` | Scale-from-Zero：收到 `/v1` 请求且无活跃 GPU 时自动拉起会话。 |
| `HF_TOKEN` | *（空）* | 可选 Hugging Face 访问令牌，用于受限仓库（如 `FLUX.1-dev`）及更高下载限额。 |
| `DEFAULT_IDLE_TIMEOUT_MIN` | `30` | 默认空闲自动关停时间（分钟）。 |
| `DEFAULT_MAX_DURATION_MIN` | `180` | 硬性最大运行时长上限（分钟），由 Watchdog 与独立熔断进程双重保障。 |
| `DEFAULT_CU_BUDGET_CAP` | `25.0` | 单会话预估 Compute Unit 消耗硬上限。 |
| `TUNNEL_LOCAL_PORT` | `18100` | 本地转发引擎流量端口（`+1` 用于远端监控侧车）。 |
| `REMOTE_LLM_PORT` | `8090` | Colab 虚拟机内 LLM 监听端口（ComfyUI 为 `8188`）。 |

---

## 测试与代码检查

```bash
source venv/bin/activate
python3 -m pytest tests/ -v
python3 -m mypy api/colabby
python3 -m black --check api tests scripts
npm --prefix web run typecheck && npm --prefix web run build
```

## 开源协议

MIT — 详见 [LICENSE](LICENSE)。
