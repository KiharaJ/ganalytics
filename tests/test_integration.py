"""Tests for the engine integration API + vehicle-pass recording."""
from __future__ import annotations

import time

from fastapi.testclient import TestClient


def auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_vehicle_pass_recorded_on_departure(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.models.detection import VehiclePass
    from app.services.ai import persistence

    persistence._on_presence("presence", {
        "camera_id": 8800, "kind": "left", "object_type": "vehicle",
        "label": "Red Car (KDX704C)", "dwell_seconds": 42.0, "moved": False,
        "presence_id": 5, "entered_at": time.time() - 42,
        "plate": "KDX704C", "plate_country": "Kenya", "color": "Red", "vehicle_type": "Car",
    })
    db = SessionLocal()
    try:
        vp = db.query(VehiclePass).filter(VehiclePass.plate_text == "KDX704C").first()
        assert vp is not None
        assert vp.color == "Red" and vp.vehicle_type == "Car" and vp.dwell_seconds == 42.0
        assert vp.entered_at is not None and vp.exited_at is not None
    finally:
        db.close()


def test_entry_gate_role_classifies_pass_and_lookup(client: TestClient, admin_token: str) -> None:
    from app.database import SessionLocal
    from app.models.camera import Camera
    from app.models.detection import VehiclePass
    from app.services.ai import persistence

    db = SessionLocal()
    try:
        cam = Camera(name="Main Entry", ip_address="10.0.0.7", port=554,
                     role="entry_gate", direction="Entering", location="Main Gate",
                     barrier_controlled=True)
        db.add(cam)
        db.commit()
        cam_id = cam.id
    finally:
        db.close()

    persistence._on_presence("presence", {
        "camera_id": cam_id, "kind": "left", "object_type": "vehicle",
        "label": "White Car (KEA123B)", "dwell_seconds": 8.0, "presence_id": 9,
        "entered_at": time.time() - 8, "plate": "KEA123B", "color": "White",
        "vehicle_type": "Car",
    })

    db = SessionLocal()
    try:
        vp = db.query(VehiclePass).filter(VehiclePass.plate_text == "KEA123B").first()
        assert vp is not None and vp.pass_type == "entry" and vp.camera_role == "entry_gate"
        assert vp.direction == "Entering" and vp.location == "Main Gate"
    finally:
        db.close()

    # Exit-verification lookup: the vehicle is known to have entered.
    r = client.get("/api/integration/vehicle-lookup?plate=KEA123B", headers=auth(admin_token))
    assert r.status_code == 200
    body = r.json()
    assert body["has_entered"] is True and body["has_exited"] is False
    assert body["last_entry"]["pass_type"] == "entry"


def test_calibrated_pass_has_direction_speed_trailer(client: TestClient, admin_token: str) -> None:
    """A calibrated camera turns motion into Entering/Exiting + km/h, and the
    trailer flag flows through to the pass and the integration feed."""
    from app.database import SessionLocal
    from app.models.camera import Camera
    from app.models.detection import VehiclePass
    from app.services.ai import persistence

    db = SessionLocal()
    try:
        cam = Camera(name="Calib Lane", ip_address="10.0.0.9", port=554,
                     role="entry_gate", inbound_motion="down", meters_per_pixel=0.05)
        db.add(cam)
        db.commit()
        cam_id = cam.id
    finally:
        db.close()

    persistence._on_presence("presence", {
        "camera_id": cam_id, "kind": "left", "object_type": "vehicle",
        "label": "White Truck (KCA999Z)", "dwell_seconds": 6.0, "presence_id": 11,
        "entered_at": time.time() - 6, "plate": "KCA999Z", "color": "White",
        "vehicle_type": "Truck", "has_trailer": True,
        # net displacement downward (Entering) and a peak speed of 40 px/s.
        "dx": 3.0, "dy": 60.0, "speed_px_s": 40.0,
    })

    db = SessionLocal()
    try:
        vp = db.query(VehiclePass).filter(VehiclePass.plate_text == "KCA999Z").first()
        assert vp is not None
        assert vp.direction == "Entering"          # dy>0 with inbound 'down'
        assert vp.speed_kmh == 7.2                  # 40 px/s * 0.05 m/px * 3.6
        assert vp.has_trailer is True
    finally:
        db.close()

    # The feed exposes the new fields.
    r = client.get("/api/integration/vehicle-passes?plate=KCA999Z", headers=auth(admin_token))
    assert r.status_code == 200
    p = r.json()["passes"][-1]
    assert p["direction"] == "Entering" and p["speed_kmh"] == 7.2 and p["has_trailer"] is True


def test_pass_carries_make_model_body_style(client: TestClient, admin_token: str) -> None:
    """A classified vehicle's make/model/year/body-style ride along on the pass
    and surface in the integration feed."""
    from app.database import SessionLocal
    from app.models.detection import VehiclePass
    from app.services.ai import persistence

    persistence._on_presence("presence", {
        "camera_id": 8810, "kind": "left", "object_type": "vehicle",
        "label": "White Toyota Land Cruiser Prado (KDG234M)", "dwell_seconds": 5.0,
        "presence_id": 21, "entered_at": time.time() - 5,
        "plate": "KDG234M", "color": "White", "vehicle_type": "Car",
        "make": "Toyota", "model": "Land Cruiser Prado", "year_estimate": 2015,
        "body_style": "SUV",
    })
    db = SessionLocal()
    try:
        vp = db.query(VehiclePass).filter(VehiclePass.plate_text == "KDG234M").first()
        assert vp is not None
        assert vp.make == "Toyota" and vp.model == "Land Cruiser Prado"
        assert vp.year_estimate == 2015 and vp.body_style == "SUV"
    finally:
        db.close()

    r = client.get("/api/integration/vehicle-passes?plate=KDG234M", headers=auth(admin_token))
    assert r.status_code == 200
    p = r.json()["passes"][-1]
    assert p["make"] == "Toyota" and p["model"] == "Land Cruiser Prado"
    assert p["year_estimate"] == 2015 and p["body_style"] == "SUV"


def test_pass_carries_classification(client: TestClient, admin_token: str) -> None:
    from app.database import SessionLocal
    from app.models.detection import VehiclePass
    from app.services.ai import persistence

    persistence._on_presence("presence", {
        "camera_id": 8820, "kind": "left", "object_type": "vehicle",
        "label": "White Toyota (GKA123A)", "dwell_seconds": 4.0, "presence_id": 31,
        "entered_at": time.time() - 4, "plate": "GKA123A", "color": "White",
        "vehicle_type": "Car", "classification": "Government",
    })
    db = SessionLocal()
    try:
        vp = db.query(VehiclePass).filter(VehiclePass.plate_text == "GKA123A").first()
        assert vp is not None and vp.classification == "Government"
    finally:
        db.close()

    p = client.get("/api/integration/vehicle-passes?plate=GKA123A",
                   headers=auth(admin_token)).json()["passes"][-1]
    assert p["classification"] == "Government"


def test_plate_prefix_sets_class_and_plate_type(client: TestClient) -> None:
    """A GK plate arriving via async OCR stamps the vehicle's class + plate type."""
    from app.database import SessionLocal
    from app.models.detection import LicensePlate, Vehicle
    from app.services.ai import persistence

    persistence._on_track_new("track_new", {
        "camera_id": 8821, "frame_index": 1,
        "object": {"label": "car", "object_type": "vehicle", "confidence": 0.9,
                   "bbox": [0, 0, 60, 40], "track_id": "gk1",
                   "attributes": {"color": "White", "vehicle_type": "Car"}},
    })
    persistence._on_recognition("recognition", {
        "camera_id": 8821, "track_id": "gk1",
        "attributes": {"plate_text": "GKB456C", "plate_country": "Kenya",
                       "plate_confidence": 0.8, "classification": "Government",
                       "class_confidence": 0.95, "class_basis": "plate:GK"},
    })
    db = SessionLocal()
    try:
        v = db.query(Vehicle).filter(Vehicle.track_id == "gk1").first()
        assert v is not None and v.classification == "Government"
        plate = db.query(LicensePlate).filter(LicensePlate.vehicle_id == v.id).first()
        assert plate is not None and plate.plate_text == "GKB456C"
        assert plate.plate_type == "government"
    finally:
        db.close()


def test_no_pass_for_non_vehicle(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.models.detection import VehiclePass
    from app.services.ai import persistence

    before = SessionLocal().query(VehiclePass).count()
    persistence._on_presence("presence", {
        "camera_id": 8801, "kind": "left", "object_type": "human",
        "label": "Person #1", "dwell_seconds": 10.0, "presence_id": 6,
        "entered_at": time.time() - 10,
    })
    after = SessionLocal().query(VehiclePass).count()
    assert after == before  # humans don't create vehicle passes


def test_integration_endpoints(client: TestClient, admin_token: str) -> None:
    # vehicle-passes feed
    r = client.get("/api/integration/vehicle-passes", headers=auth(admin_token))
    assert r.status_code == 200
    body = r.json()
    assert "passes" in body and "cursor" in body

    # state snapshot for a camera (not running -> empty but valid shape)
    s = client.get("/api/integration/state?camera_id=1", headers=auth(admin_token))
    assert s.status_code == 200
    assert "people_present" in s.json() and "as_of" in s.json()

    # incremental events feed
    e = client.get("/api/integration/events", headers=auth(admin_token))
    assert e.status_code == 200 and "events" in e.json()

    # auth required
    assert client.get("/api/integration/vehicle-passes").status_code == 401
