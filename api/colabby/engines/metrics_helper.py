"""Zero-dependency remote system telemetry sidecar (CPU, RAM, GPU VRAM, Disk) for Colab."""

from __future__ import annotations

METRICS_REMOTE_PORT = 8199


def build_metrics_sidecar_block(port: int = METRICS_REMOTE_PORT) -> str:
    """Return a bash snippet that starts a lightweight stdlib HTTP `/metrics` server on Colab."""
    return f"""cat <<'METRICS_PY' > /tmp/colabby_metrics.py
import http.server
import json
import os
import shutil
import subprocess
import time

PORT = {port}

def _read_cpu_pct() -> tuple[float, int]:
    cores = os.cpu_count() or 1
    try:
        def _snap() -> tuple[int, int]:
            with open("/proc/stat", "r", encoding="utf-8") as fh:
                parts = [int(x) for x in fh.readline().split()[1:]]
            idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
            return idle, sum(parts)

        idle1, tot1 = _snap()
        time.sleep(0.12)
        idle2, tot2 = _snap()
        dt = tot2 - tot1
        if dt > 0:
            return round(max(0.0, min(100.0, (1.0 - (idle2 - idle1) / dt) * 100.0)), 1), cores
    except Exception:
        pass
    try:
        load1 = os.getloadavg()[0]
        return round(min(100.0, (load1 / cores) * 100.0), 1), cores
    except Exception:
        return 0.0, cores

def _read_ram() -> tuple[int, int]:
    total = 0
    avail = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
    except Exception:
        pass
    return max(0, total - avail), total

def _read_disk() -> tuple[int, int]:
    try:
        target = "/content" if os.path.isdir("/content") else "/"
        usage = shutil.disk_usage(target)
        return int(usage.used), int(usage.total)
    except Exception:
        return 0, 0

def _read_gpu() -> dict[str, object]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            return {{}}
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            return {{
                "gpu_name": parts[0],
                "vram_used_bytes": int(float(parts[1]) * 1024 * 1024),
                "vram_total_bytes": int(float(parts[2]) * 1024 * 1024),
                "gpu_util_pct": float(parts[3]),
                "gpu_temp_c": int(float(parts[4])),
            }}
    except Exception:
        pass
    return {{}}

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path != "/metrics":
            self.send_response(404)
            self.end_headers()
            return
        cpu_pct, cores = _read_cpu_pct()
        ram_used, ram_total = _read_ram()
        disk_used, disk_total = _read_disk()
        payload = {{
            "cpu_pct": cpu_pct,
            "cpu_cores": cores,
            "ram_used_bytes": ram_used,
            "ram_total_bytes": ram_total,
            "disk_used_bytes": disk_used,
            "disk_total_bytes": disk_total,
            **_read_gpu(),
        }}
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
METRICS_PY
if ! curl -fsS http://127.0.0.1:{port}/metrics >/dev/null 2>&1; then
  nohup python3 /tmp/colabby_metrics.py > /tmp/colabby_metrics.log 2>&1 < /dev/null &
fi"""
