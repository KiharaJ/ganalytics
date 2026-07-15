"""Tests for Phase 4 analytics (summary, timeseries, heatmap, search)."""
from __future__ import annotations

from datetime import datetime

from fastapi.testclient import TestClient


def auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _seed(camera_direction: str = "Entering") -> int:
    """Seed an isolated camera with detections/vehicles/animals; return camera id."""
    from app.database import SessionLocal
    from app.models.camera import Camera
    from app.models.detection import Animal, Detection, Vehicle

    db = SessionLocal()
    try:
        cam = Camera(
            name="Analytics Cam", ip_address="10.0.0.9", port=554,
            direction=camera_direction, width=1920, height=1080,
        )
        db.add(cam)
        db.flush()
        now = datetime.utcnow()
        # 3 vehicles, 1 human, 1 animal — spread across the frame.
        coords = [(100, 100), (900, 500), (1500, 900)]
        for i, (x, y) in enumerate(coords):
            db.add(Detection(
                camera_id=cam.id, track_id=f"v{i}", object_type="vehicle",
                label="car", confidence=0.9, bbox_x=x, bbox_y=y, bbox_w=80, bbox_h=60,
                frame_ts=now,
            ))
        db.add(Detection(camera_id=cam.id, track_id="h1", object_type="human",
                          label="person", confidence=0.8, bbox_x=200, bbox_y=200,
                          bbox_w=40, bbox_h=80, frame_ts=now))
        db.add(Detection(camera_id=cam.id, track_id="a1", object_type="animal",
                          label="zebra", confidence=0.7, bbox_x=700, bbox_y=300,
                          bbox_w=120, bbox_h=90, frame_ts=now))
        db.add(Vehicle(track_id="v0", vehicle_type="Car", color="White"))
        db.add(Vehicle(track_id="v1", vehicle_type="Car", color="White"))
        db.add(Vehicle(track_id="v2", vehicle_type="Truck", color="Black"))
        db.add(Animal(track_id="a1", species="Zebra", confidence=0.7))
        db.commit()
        return cam.id
    finally:
        db.close()


def test_summary(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.services import analytics

    cam_id = _seed("Entering")
    db = SessionLocal()
    try:
        s = analytics.summary(db, cam_id, None, None)
        assert s["total_detections"] == 5
        assert s["by_object_type"] == {"vehicle": 3, "human": 1, "animal": 1}
        assert s["unique_tracks"] == 5
        assert s["traffic"]["entering"] == 3  # camera direction = Entering
        assert s["peak_hour"] is not None
        # colour / species breakdowns are global (no camera_id on those tables)
        assert s["vehicle_colors"].get("White", 0) >= 2
        assert s["animal_species"].get("Zebra", 0) >= 1
    finally:
        db.close()


def test_summary_and_search_make_model(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.models.detection import Vehicle
    from app.services import analytics

    db = SessionLocal()
    try:
        db.add(Vehicle(track_id="amm0", vehicle_type="Car", make="Toyota", model="Hilux"))
        db.add(Vehicle(track_id="amm1", vehicle_type="Car", make="Toyota", model="Vitz",
                       attributes={"body_style": "Hatchback"}))
        db.add(Vehicle(track_id="amm2", vehicle_type="Car", make="Nissan", model="Note"))
        db.commit()

        s = analytics.summary(db, None, None, None)
        assert s["vehicle_makes"].get("Toyota", 0) >= 2
        assert any("Toyota" in k for k in s["vehicle_models"])

        # Filter by make returns enriched vehicle rows.
        res = analytics.search(db, make="Toyota")
        toyotas = res.get("vehicles", [])
        assert toyotas and all(v["make"] == "Toyota" for v in toyotas)
        assert any(v["model"] == "Vitz" and v["body_style"] == "Hatchback" for v in toyotas)
        # Filter by model.
        assert analytics.search(db, model="Note")["vehicles"][0]["make"] == "Nissan"
    finally:
        db.close()


def test_summary_and_search_classification(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.models.detection import Vehicle
    from app.services import analytics

    db = SessionLocal()
    try:
        db.add(Vehicle(track_id="cls0", vehicle_type="Bus", classification="Bus"))
        db.add(Vehicle(track_id="cls1", vehicle_type="Car", make="Toyota",
                       classification="Government"))
        db.commit()

        s = analytics.summary(db, None, None, None)
        assert s["vehicle_classes"].get("Government", 0) >= 1
        assert s["vehicle_classes"].get("Bus", 0) >= 1

        res = analytics.search(db, classification="Government")
        assert res["vehicles"] and all(v["classification"] == "Government"
                                       for v in res["vehicles"])
    finally:
        db.close()


def test_timeseries_camera_scoped(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.services import analytics

    cam_id = _seed()
    db = SessionLocal()
    try:
        ts = analytics.timeseries(db, "detections", "hour", cam_id, None, None)
        assert sum(p["count"] for p in ts["points"]) == 5
    finally:
        db.close()


def test_timeseries_bad_metric(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.services import analytics

    db = SessionLocal()
    try:
        try:
            analytics.timeseries(db, "nonsense", "hour", None, None, None)
            assert False, "expected ValueError"
        except ValueError:
            pass
    finally:
        db.close()


def test_heatmap(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.services import analytics

    cam_id = _seed()
    db = SessionLocal()
    try:
        hm = analytics.heatmap(db, cam_id, None, None, grid=16)
        assert hm["grid"] == 16 and hm["frame_width"] == 1920
        assert sum(sum(row) for row in hm["cells"]) == 5
        assert hm["max"] >= 1
    finally:
        db.close()


def test_search_filters(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.services import analytics

    cam_id = _seed()
    db = SessionLocal()
    try:
        res = analytics.search(db, object_type="vehicle", camera_id=cam_id, color="White")
        assert len(res["detections"]) == 3
        assert all(d["object_type"] == "vehicle" for d in res["detections"])
        assert "vehicles" in res and any(v["color"] == "White" for v in res["vehicles"])
    finally:
        db.close()


def test_analytics_endpoints(client: TestClient, admin_token: str) -> None:
    cam_id = _seed()
    assert client.get("/api/analytics/summary", headers=auth(admin_token)).status_code == 200
    assert client.get(
        f"/api/analytics/timeseries?metric=detections&camera_id={cam_id}",
        headers=auth(admin_token),
    ).status_code == 200
    assert client.get(
        f"/api/analytics/heatmap?camera_id={cam_id}", headers=auth(admin_token)
    ).status_code == 200
    assert client.get(
        "/api/analytics/search?object_type=vehicle&color=White", headers=auth(admin_token)
    ).status_code == 200
    # unauthenticated is rejected
    assert client.get("/api/analytics/summary").status_code == 401
