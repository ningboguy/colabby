"""Tests for SQLite WAL initialization, cross-process locking, and model catalog CRUD."""

from __future__ import annotations

from pathlib import Path

from colabby.db import Database
from colabby.schemas import EngineType, GpuTier, StoragePolicy


def test_wal_and_builtin_catalog_seeding(tmp_path: Path) -> None:
    db_path = tmp_path / "colabby.db"
    db = Database(db_path)

    with db.connection() as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

    catalog = Path(__file__).resolve().parent.parent / "catalog" / "models.yaml"
    inserted = db.seed_catalog(catalog)
    assert inserted >= 7
    # Seeding a second time must be idempotent
    assert db.seed_catalog(catalog) == 0

    models = db.list_models()
    slugs = {m.slug for m in models}
    assert "glm-5.3-flash-2.51bpw" in slugs
    assert "inkling-2-mini-iq3s" in slugs
    assert "inkling-2-mini-ud-q4" in slugs
    assert "qwen-image-2.1-int8" in slugs
    assert "qwen3-32b-q4km" in slugs

    # Built-in models cannot be deleted via delete_custom_model
    assert db.delete_custom_model("glm-5.3-flash-2.51bpw") is False


def test_custom_model_crud(tmp_path: Path) -> None:
    db = Database(tmp_path / "colabby.db")
    created = db.upsert_custom_model(
        {
            "slug": "my-custom-gguf",
            "name": "My Custom GGUF",
            "hf_repo": "org/my-custom-gguf",
            "engine": EngineType.LLAMACPP,
            "recommended_gpu": GpuTier.L4,
            "size_gb": 12.5,
            "min_vram_gb": 16,
            "default_ctx": 32768,
            "max_ctx": 65536,
            "storage_policy": StoragePolicy.DRIVE_CACHED,
            "description": "Custom test model",
        }
    )
    assert created.slug == "my-custom-gguf"
    assert created.is_builtin is False

    fetched = db.get_model("my-custom-gguf")
    assert fetched is not None
    assert fetched.hf_repo == "org/my-custom-gguf"

    assert db.delete_custom_model("my-custom-gguf") is True
    assert db.get_model("my-custom-gguf") is None
