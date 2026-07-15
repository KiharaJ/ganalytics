"""Pytest fixtures: isolated SQLite DB + FastAPI test client."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# Configure the app via env BEFORE importing it (settings are cached).
_TMP = Path(tempfile.mkdtemp(prefix="avap_test_"))
os.environ["AVAP_DATABASE_URL"] = f"sqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ["AVAP_MEDIA_ROOT"] = str(_TMP / "media")
os.environ["AVAP_SECRET_KEY"] = "test-secret-key-that-is-definitely-long-enough-0123456789"
os.environ["AVAP_BOOTSTRAP_ADMIN_EMAIL"] = "admin@avap.local"
os.environ["AVAP_BOOTSTRAP_ADMIN_PASSWORD"] = "testpass123"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


@pytest.fixture
def admin_token(client: TestClient) -> str:
    resp = client.post(
        "/api/auth/login",
        data={"username": "admin@avap.local", "password": "testpass123"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]
