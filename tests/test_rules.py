"""Tests for the Phase 5 alert rules engine and API."""
from __future__ import annotations

import time

from fastapi.testclient import TestClient


def auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _snap(active):
    return {"active": active, "counts": {}, "people_present": 0, "total_present": len(active)}


def test_dwell_rule_fires_alert(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.models.event import Alert, Severity
    from app.models.rule import Rule
    from app.services.ai.rules import get_rule_engine

    db = SessionLocal()
    try:
        db.add(Rule(name="Loiter", object_type="human", min_dwell_seconds=5,
                    severity=Severity.WARNING))
        db.commit()
    finally:
        db.close()

    eng = get_rule_engine()
    eng.mark_dirty()
    snap = _snap([{"id": 901, "object_type": "human", "label": "Person #1",
                   "dwell_seconds": 9.0, "moved": False, "track_count": 1}])
    eng.evaluate(camera_id=5001, snapshot=snap, now=time.time())

    db = SessionLocal()
    try:
        al = db.query(Alert).filter(Alert.rule_name == "Loiter").first()
        assert al is not None and "dwelling" in (al.message or "")
    finally:
        db.close()


def test_dwell_rule_does_not_fire_below_threshold(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.models.event import Alert
    from app.models.rule import Rule
    from app.services.ai.rules import get_rule_engine

    db = SessionLocal()
    try:
        db.add(Rule(name="LoiterHigh", object_type="human", min_dwell_seconds=100))
        db.commit()
    finally:
        db.close()
    eng = get_rule_engine()
    eng.mark_dirty()
    eng.evaluate(5002, _snap([{"id": 902, "object_type": "human", "label": "Person #1",
                               "dwell_seconds": 3.0, "moved": False, "track_count": 1}]), time.time())
    db = SessionLocal()
    try:
        assert db.query(Alert).filter(Alert.rule_name == "LoiterHigh").first() is None
    finally:
        db.close()


def test_count_rule_fires(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.models.event import Alert
    from app.models.rule import Rule
    from app.services.ai.rules import get_rule_engine

    db = SessionLocal()
    try:
        db.add(Rule(name="Crowd", object_type="human", min_count=3))
        db.commit()
    finally:
        db.close()
    eng = get_rule_engine()
    eng.mark_dirty()
    people = [{"id": 910 + i, "object_type": "human", "label": f"Person #{i}",
               "dwell_seconds": 2.0, "moved": False, "track_count": 1} for i in range(3)]
    eng.evaluate(5003, _snap(people), time.time())
    db = SessionLocal()
    try:
        al = db.query(Alert).filter(Alert.rule_name == "Crowd").first()
        assert al is not None and ">= 3" in (al.message or "")
    finally:
        db.close()


def test_rule_crud_and_rbac(client: TestClient, admin_token: str) -> None:
    r = client.post("/api/rules", json={"name": "Anim", "object_type": "animal"},
                    headers=auth(admin_token))
    assert r.status_code == 201
    rid = r.json()["id"]
    assert any(x["id"] == rid for x in client.get("/api/rules", headers=auth(admin_token)).json())
    assert client.delete(f"/api/rules/{rid}", headers=auth(admin_token)).status_code == 204

    # viewer cannot create rules
    client.post("/api/users", json={"email": "rv@avap.local", "password": "viewerpass1",
                                    "role": "viewer"}, headers=auth(admin_token))
    tok = client.post("/api/auth/login",
                      data={"username": "rv@avap.local", "password": "viewerpass1"}).json()["access_token"]
    assert client.post("/api/rules", json={"name": "x"}, headers=auth(tok)).status_code == 403


def test_alert_acknowledge(client: TestClient, admin_token: str) -> None:
    from app.database import SessionLocal
    from app.models.event import Alert

    db = SessionLocal()
    try:
        a = Alert(rule_name="t", message="m")
        db.add(a)
        db.commit()
        aid = a.id
    finally:
        db.close()
    r = client.post(f"/api/alerts/{aid}/ack", headers=auth(admin_token))
    assert r.status_code == 200 and r.json()["acknowledged"] is True
