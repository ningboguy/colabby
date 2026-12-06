"""Local environment diagnostics for Colab CLI, SSH, rclone, Node, and DeepSeek Harness."""

from __future__ import annotations

from pathlib import Path
import os
import shutil
import subprocess
import sys

from .config import Settings
from .drive.vault import DriveVault
from .harness.dsh import check_node_version
from .schemas import DoctorCheck


def run_environment_doctor(settings: Settings, vault: DriveVault) -> list[DoctorCheck]:
    """Inspect local prerequisites without spending CU or failing on missing tools."""
    checks: list[DoctorCheck] = []

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks.append(
        DoctorCheck(
            name="python3.11",
            ok=(sys.version_info.major, sys.version_info.minor) == (3, 11),
            version=py_ver,
            detail="Recommended Python 3.11 runtime",
            install_hint="python3.11 -m venv venv",
        )
    )

    colab_path = settings.resolved_colab_bin
    colab_found = Path(colab_path).exists() or shutil.which(colab_path) is not None
    checks.append(
        DoctorCheck(
            name="google-colab-cli",
            ok=colab_found,
            version="installed" if colab_found else "missing",
            detail=f"Checked {colab_path}",
            install_hint="pip install google-colab-cli && colab login",
        )
    )

    ssh_ok = shutil.which("ssh") is not None
    key_exists = settings.resolved_ssh_key.exists()
    checks.append(
        DoctorCheck(
            name="ssh-ed25519-key",
            ok=ssh_ok and key_exists,
            version="ready" if (ssh_ok and key_exists) else "not generated yet",
            detail=f"Key path: {settings.resolved_ssh_key} (auto-generated on first real run)",
            install_hint=f'ssh-keygen -t ed25519 -N "" -f {settings.resolved_ssh_key}',
        )
    )

    rclone_ok = vault.is_rclone_available()
    conf_path = vault.find_rclone_conf()
    rclone_remote_ok = False
    rclone_check_ok = False
    rclone_version = "installed" if rclone_ok else "missing"
    rclone_detail = f"Remote '{settings.rclone_remote}:' for 2 TB Google Drive Vault"
    rclone_hint = (
        f"curl https://rclone.org/install.sh | sudo bash && rclone config  "
        f"# create Drive remote '{settings.rclone_remote}'"
    )
    if rclone_ok and conf_path is not None:
        proc = subprocess.run(
            [settings.rclone_bin, "listremotes"],
            capture_output=True,
            text=True,
            check=False,
        )
        rclone_remote_ok = f"{settings.rclone_remote}:" in proc.stdout
    if rclone_ok and rclone_remote_ok:
        if settings.gpu_real_enabled:
            try:
                probe = subprocess.run(
                    [
                        settings.rclone_bin,
                        "about",
                        f"{settings.rclone_remote}:",
                        "--json",
                        "--contimeout",
                        "5s",
                        "--timeout",
                        "10s",
                        "--retries",
                        "1",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=12,
                )
            except subprocess.TimeoutExpired:
                rclone_check_ok = False
                rclone_version = "timeout"
                rclone_detail = (
                    f"Remote '{settings.rclone_remote}:' timed out contacting Google Drive"
                )
                rclone_hint = f"rclone about {settings.rclone_remote}: --json"
            else:
                if probe.returncode == 0:
                    rclone_check_ok = True
                    rclone_version = "configured"
                else:
                    err_text = (probe.stderr or probe.stdout or "").strip()
                    err_low = err_text.lower()
                    rclone_check_ok = False
                    rclone_hint = f"rclone config reconnect {settings.rclone_remote}:"
                    if (
                        "invalid_grant" in err_low
                        or "couldn't fetch token" in err_low
                        or "token expired" in err_low
                    ):
                        rclone_version = "token expired"
                        rclone_detail = (
                            f"Remote '{settings.rclone_remote}:' OAuth token expired or revoked"
                        )
                    else:
                        rclone_version = "auth error"
                        snippet = err_text.splitlines()[-1][:160] if err_text else "unknown error"
                        rclone_detail = (
                            f"Remote '{settings.rclone_remote}:' check failed: {snippet}"
                        )
        else:
            rclone_check_ok = True
            rclone_version = "configured"
    checks.append(
        DoctorCheck(
            name="rclone-drive",
            ok=rclone_check_ok,
            version=rclone_version,
            detail=rclone_detail,
            install_hint=rclone_hint,
        )
    )

    node_ok, node_ver, meets_floor = check_node_version()
    checks.append(
        DoctorCheck(
            name="nodejs-for-dsh",
            ok=node_ok and meets_floor,
            version=node_ver or "missing",
            detail="DeepSeek Harness requires Node >= 24.22.2",
            install_hint="fnm install 24.22.3 && fnm use 24.22.3",
        )
    )

    dsh_found = shutil.which("dsh") is not None or shutil.which("npx") is not None
    checks.append(
        DoctorCheck(
            name="deepseek-harness",
            ok=dsh_found and meets_floor,
            version=(
                "dsh"
                if shutil.which("dsh")
                else ("npx @deepseek-ai/dsh" if dsh_found else "missing")
            ),
            detail="Agent harness Web UI & CLI",
            install_hint="npm i -g @deepseek-ai/dsh  # or run via npx @deepseek-ai/dsh web",
        )
    )

    hf_tok = (settings.hf_token or os.environ.get("HF_TOKEN") or "").strip()
    checks.append(
        DoctorCheck(
            name="huggingface-token",
            ok=True,
            version="configured" if hf_tok else "public-only",
            detail=(
                "HF_TOKEN configured for gated models (FLUX.1-dev, gated LLMs) and higher rate limits"
                if hf_tok
                else "Optional: set HF_TOKEN in .env for gated repos like FLUX.1-dev"
            ),
            install_hint="Add HF_TOKEN=hf_... to .env",
        )
    )

    return checks
