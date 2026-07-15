"""Media storage abstraction.

The rest of the platform references media by an opaque ``storage_key`` and
never touches the filesystem/cloud directly, so swapping local disk for S3/GCS
later is a single-class change.
"""
from __future__ import annotations

from app.config import settings
from app.services.storage.base import StorageBackend
from app.services.storage.local import LocalStorage

_backend: StorageBackend | None = None


def get_storage() -> StorageBackend:
    global _backend
    if _backend is None:
        if settings.storage_backend == "local":
            _backend = LocalStorage(settings.media_path)
        else:  # pragma: no cover - future backends (s3, gcs)
            raise ValueError(f"Unknown storage backend: {settings.storage_backend}")
    return _backend


__all__ = ["StorageBackend", "LocalStorage", "get_storage"]
