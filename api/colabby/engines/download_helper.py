"""Shared Hugging Face download block generator with non-TTY speed telemetry."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
from urllib.parse import quote


def build_hf_env_setup(hf_token: str = "") -> str:
    """Return a bash snippet exporting HF_TOKEN when configured (without echoing secrets)."""
    tok = hf_token.strip()
    if not tok:
        return ""
    return f"export HF_TOKEN={shlex.quote(tok)}"


def build_hf_download_block(
    hf_repo: str,
    local_dir: str,
    allow_patterns: list[str] | None = None,
) -> str:
    """Return a bash snippet that runs HF snapshot_download with flushed speed/ETA logs."""
    repo_py = json.dumps(hf_repo)
    dir_py = json.dumps(local_dir)
    patterns_py = json.dumps(allow_patterns) if allow_patterns is not None else "None"

    return f"""HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 python3 - <<'PY'
import fnmatch
import os
import shutil
import threading
import time
from huggingface_hub import HfApi, snapshot_download

repo_id = {repo_py}
local_dir = {dir_py}
allow_patterns = {patterns_py}

def _fmt_bytes(num_bytes: float) -> str:
    if num_bytes >= 1024 ** 3:
        return f"{{num_bytes / (1024 ** 3):.2f}} GiB"
    return f"{{num_bytes / (1024 ** 2):.1f}} MiB"

def _fmt_eta(seconds: float) -> str:
    secs = max(0, int(seconds))
    mins, rem = divmod(secs, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{{hours}}h{{mins:02d}}m"
    if mins:
        return f"{{mins}}m{{rem:02d}}s"
    return f"{{rem}}s"

def _dir_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            fpath = os.path.join(root, name)
            try:
                total += os.path.getsize(fpath)
            except OSError:
                pass
    return total

total_bytes = 0
try:
    info = HfApi().repo_info(repo_id=repo_id, files_metadata=True)
    for sib in getattr(info, "siblings", None) or []:
        rfilename = getattr(sib, "rfilename", "") or ""
        size = getattr(sib, "size", None) or 0
        if allow_patterns and not any(fnmatch.fnmatch(rfilename, pat) for pat in allow_patterns):
            continue
        total_bytes += size
except Exception:
    total_bytes = 0

done_event = threading.Event()
start_ts = time.monotonic()

def _monitor() -> None:
    prev_bytes = _dir_bytes(local_dir)
    prev_ts = time.monotonic()
    while not done_event.wait(3.0):
        now = time.monotonic()
        cur_bytes = _dir_bytes(local_dir)
        dt = max(0.1, now - prev_ts)
        inst_speed = max(0.0, (cur_bytes - prev_bytes) / dt)
        elapsed = max(0.1, now - start_ts)
        avg_speed = cur_bytes / elapsed
        speed_mib = inst_speed / (1024 * 1024)
        if total_bytes > 0:
            pct = min(100.0, (cur_bytes / total_bytes) * 100.0)
            rate = inst_speed if inst_speed > 0 else avg_speed
            eta_str = _fmt_eta((total_bytes - cur_bytes) / rate) if rate > 0 and cur_bytes < total_bytes else "0s"
            print(
                f"[download] {{_fmt_bytes(cur_bytes)}} / {{_fmt_bytes(total_bytes)}} ({{pct:.1f}}%) · {{speed_mib:.1f}} MiB/s · ETA {{eta_str}}",
                flush=True,
            )
        else:
            print(f"[download] {{_fmt_bytes(cur_bytes)}} · {{speed_mib:.1f}} MiB/s", flush=True)
        prev_bytes = cur_bytes
        prev_ts = now

thread = threading.Thread(target=_monitor, daemon=True)
thread.start()
try:
    kwargs = {{"repo_id": repo_id, "local_dir": local_dir, "max_workers": 8}}
    if allow_patterns:
        kwargs["allow_patterns"] = allow_patterns
    snapshot_download(**kwargs)
    shutil.rmtree(os.path.join(local_dir, ".cache"), ignore_errors=True)
finally:
    done_event.set()
    thread.join(timeout=1.0)

elapsed = max(0.1, time.monotonic() - start_ts)
final_bytes = _dir_bytes(local_dir)
avg_mib = (final_bytes / elapsed) / (1024 * 1024)
print(
    f"[download] Complete: {{_fmt_bytes(final_bytes)}} in {{_fmt_eta(elapsed)}} ({{avg_mib:.1f}} MiB/s)",
    flush=True,
)
PY"""


def build_aria2_hf_download_block(
    hf_repo: str,
    local_dir: str,
    filenames: list[str],
) -> str:
    """Download explicit HF files via 16-connection aria2c with fixed `-o` names and HF fallback."""
    fallback = build_hf_download_block(hf_repo, local_dir, filenames)
    if not filenames:
        return fallback

    local_dir_q = shlex.quote(local_dir)
    lines: list[str] = [
        "if ! command -v aria2c >/dev/null 2>&1; then",
        "  apt-get -qq update >/dev/null 2>&1 && apt-get -qq install -y aria2 >/dev/null 2>&1 || true",
        "fi",
        "if command -v aria2c >/dev/null 2>&1; then",
        f"  mkdir -p {local_dir_q}",
        "  ARIA_AUTH=()",
        '  if [ -n "${HF_TOKEN:-}" ]; then ARIA_AUTH=(--header="Authorization: Bearer ${HF_TOKEN}"); fi',
        "  ARIA_OK=1",
    ]
    for fn in filenames:
        clean_rel = fn.lstrip("/")
        base_name = Path(clean_rel).name
        if not base_name:
            continue
        url = f"https://huggingface.co/{hf_repo}/resolve/main/{quote(clean_rel, safe='/')}"
        url_q = shlex.quote(url)
        out_q = shlex.quote(base_name)
        lines.append(f'  echo "[download] aria2c (16x): {base_name}"')
        lines.append(
            f"  if ! aria2c -x 16 -s 16 -k 1M --continue=true --file-allocation=none "
            f"--console-log-level=warn --summary-interval=5 "
            f'"${{ARIA_AUTH[@]}}" -d {local_dir_q} -o {out_q} {url_q}; then'
        )
        lines.append("    ARIA_OK=0")
        lines.append("  fi")

    lines.extend(
        [
            '  if [ "$ARIA_OK" != "1" ]; then',
            '    echo "[download] aria2c incomplete; falling back to huggingface_hub..."',
            fallback,
            "  else",
            f'    echo "[download] Complete: {len(filenames)} file(s) via aria2c"',
            "  fi",
            "else",
            fallback,
            "fi",
        ]
    )
    return "\n".join(lines)
