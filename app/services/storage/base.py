"""Abstract storage backend interface."""
from __future__ import annotations

import abc


class StorageBackend(abc.ABC):
    """Stores opaque byte blobs under a string key and resolves them back."""

    @abc.abstractmethod
    def save(self, key: str, data: bytes) -> str:
        """Persist ``data`` under ``key``; return the canonical key."""

    @abc.abstractmethod
    def load(self, key: str) -> bytes:
        ...

    @abc.abstractmethod
    def url_for(self, key: str) -> str:
        """Return a locator the dashboard/API can serve or redirect to."""

    @abc.abstractmethod
    def exists(self, key: str) -> bool:
        ...

    @abc.abstractmethod
    def delete(self, key: str) -> None:
        ...

    @abc.abstractmethod
    def purge_older_than(self, prefix: str, max_age_seconds: float) -> int:
        """Delete stored objects under ``prefix`` older than ``max_age_seconds``.

        Returns the number removed. Backend-agnostic retention hook so snapshot
        cleanup works the same on local disk today and object storage later.
        """
        ...
