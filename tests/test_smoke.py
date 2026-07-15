"""Smoke tests covering boot, auth, RBAC and camera onboarding."""
from __future__ import annotations

from fastapi.testclient import TestClient


def auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_health_is_public(client: TestClient) -> None:
    r = client.get("/api/system/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_dashboard_and_login_pages_render(client: TestClient) -> None:
    assert client.get("/").status_code == 200
    assert client.get("/login").status_code == 200


def test_login_and_me(client: TestClient, admin_token: str) -> None:
    r = client.get("/api/auth/me", headers=auth(admin_token))
    assert r.status_code == 200
    assert r.json()["role"] == "admin"


def test_bad_login_rejected(client: TestClient) -> None:
    r = client.post("/api/auth/login", data={"username": "admin@avap.local", "password": "wrong"})
    assert r.status_code == 401


def test_cameras_require_auth(client: TestClient) -> None:
    assert client.get("/api/cameras").status_code == 401


def test_create_and_fetch_camera(client: TestClient, admin_token: str) -> None:
    # 127.0.0.1:1 refuses immediately -> background probe resolves to "unreachable".
    payload = {
        "name": "Test Gate", "ip_address": "127.0.0.1", "port": 1,
        "onvif_port": None, "location": "Sekenani Gate", "direction": "Entering",
    }
    r = client.post("/api/cameras", json=payload, headers=auth(admin_token))
    assert r.status_code == 201, r.text
    cam_id = r.json()["id"]

    got = client.get(f"/api/cameras/{cam_id}", headers=auth(admin_token))
    assert got.status_code == 200
    assert got.json()["name"] == "Test Gate"

    listing = client.get("/api/cameras", headers=auth(admin_token))
    assert any(c["id"] == cam_id for c in listing.json())


def test_test_connection_unreachable(client: TestClient, admin_token: str) -> None:
    payload = {"name": "x", "ip_address": "127.0.0.1", "port": 1, "onvif_port": None}
    r = client.post("/api/cameras/test-connection", json=payload, headers=auth(admin_token))
    assert r.status_code == 200
    assert r.json()["reachable"] is False


def test_rbac_viewer_cannot_create_camera(client: TestClient, admin_token: str) -> None:
    # Admin creates a viewer, then the viewer is blocked from creating cameras.
    client.post(
        "/api/users",
        json={"email": "viewer@avap.local", "password": "viewerpass1", "role": "viewer"},
        headers=auth(admin_token),
    )
    tok = client.post(
        "/api/auth/login",
        data={"username": "viewer@avap.local", "password": "viewerpass1"},
    ).json()["access_token"]
    r = client.post(
        "/api/cameras",
        json={"name": "n", "ip_address": "127.0.0.1", "port": 1, "onvif_port": None},
        headers=auth(tok),
    )
    assert r.status_code == 403
