"""Local-filesystem storage backend."""
from __future__ import annotations

from pathlib import Path

from app.services.storage.base import StorageBackend


class LocalStorage(StorageBackend):
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        # Prevent path traversal; keys are relative POSIX-style strings.
        safe = Path(key.lstrip("/"))
        if ".." in safe.parts:
            raise ValueError(f"Unsafe storage key: {key}")
        return self.root / safe

    def save(self, key: str, data: bytes) -> str:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key

    def load(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def url_for(self, key: str) -> str:
        return f"/media/{key.lstrip('/')}"

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def delete(self, key: str) -> None:
        p = self._path(key)
        if p.exists():
            p.unlink()

    def purge_older_than(self, prefix: str, max_age_seconds: float) -> int:
        import time

        base = self._path(prefix)
        if not base.exists():
            return 0
        cutoff = time.time() - max_age_seconds
        removed = 0
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
                    removed += 1
            except OSError:
                pass  # file vanished / permission — skip, best-effort
        return removed
