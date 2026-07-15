"""Tests for the maintenance (clear history / reset) endpoints."""
from __future__ import annotations

from fastapi.testclient import TestClient


def auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _seed_history() -> int:
    from app.database import SessionLocal
    from app.models.camera import Camera
    from app.models.detection import Detection
    from app.models.event import Event

    db = SessionLocal()
    try:
        cam = Camera(name="Clear Test", ip_address="10.0.0.5", port=554)
        db.add(cam)
        db.flush()
        db.add(Detection(camera_id=cam.id, object_type="vehicle", label="car", confidence=0.9))
        db.add(Event(camera_id=cam.id, event_type="Vehicle Arrived", summary="x"))
        db.commit()
        return cam.id
    finally:
        db.close()


def _counts():
    from app.database import SessionLocal
    from app.models.camera import Camera
    from app.models.detection import Detection
    from app.models.event import Event
    from app.models.user import User

    db = SessionLocal()
    try:
        return {
            "cameras": db.query(Camera).count(),
            "detections": db.query(Detection).count(),
            "events": db.query(Event).count(),
            "users": db.query(User).count(),
        }
    finally:
        db.close()


def test_clear_history_requires_admin(client: TestClient, admin_token: str) -> None:
    client.post("/api/users", json={"email": "v2@avap.local", "password": "viewerpass1",
                                    "role": "viewer"}, headers=auth(admin_token))
    tok = client.post("/api/auth/login",
                      data={"username": "v2@avap.local", "password": "viewerpass1"}).json()["access_token"]
    assert client.post("/api/admin/clear-history", headers=auth(tok)).status_code == 403


def test_clear_history_keeps_cameras_and_users(client: TestClient, admin_token: str) -> None:
    _seed_history()
    before = _counts()
    assert before["detections"] >= 1 and before["events"] >= 1

    r = client.post("/api/admin/clear-history", headers=auth(admin_token))
    assert r.status_code == 200
    after = _counts()
    assert after["detections"] == 0
    assert after["events"] == 0
    assert after["cameras"] == before["cameras"]   # cameras preserved
    assert after["users"] == before["users"]       # users preserved


def test_clear_all_removes_cameras_but_keeps_users(client: TestClient, admin_token: str) -> None:
    _seed_history()
    r = client.post("/api/admin/clear-all", headers=auth(admin_token))
    assert r.status_code == 200
    after = _counts()
    assert after["cameras"] == 0
    assert after["detections"] == 0
    assert after["users"] >= 1
