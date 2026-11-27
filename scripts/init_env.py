#!/usr/bin/env python3
"""Initialize local .env and data directory for Colabby."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil


def init_env(root: Path, *, force: bool = False) -> Path:
    """Create .env from .env.example if missing (or when force=True) and ensure data/ exists."""
    example = root / ".env.example"
    env_file = root / ".env"
    if not example.exists():
        raise FileNotFoundError(f"Missing template: {example}")
    if force or not env_file.exists():
        shutil.copyfile(example, env_file)
    (root / "data").mkdir(parents=True, exist_ok=True)
    return env_file


def main() -> None:
    """CLI entrypoint for initializing Colabby environment files."""
    parser = argparse.ArgumentParser(description="Initialize Colabby .env and data directory.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing .env")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    env_path = init_env(root, force=args.force)
    print(f"Initialized {env_path}")


if __name__ == "__main__":
    main()
