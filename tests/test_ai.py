"""Unit + integration tests for the Phase 2 AI pipeline.

These avoid loading any model: taxonomy, the event bus, and the persistence
subscriber are all model-independent. The route test tolerates both the
"AI installed" and "AI absent" environments.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.services.ai.events import TOPIC_DETECTION, TOPIC_TRACK_NEW, EventBus
from app.services.ai.taxonomy import classify


def auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_taxonomy_classification() -> None:
    assert classify("car") == "vehicle"
    assert classify("truck") == "vehicle"
    assert classify("person") == "human"
    assert classify("zebra") == "animal"
    assert classify("elephant") == "animal"
    assert classify("lion") == "animal"          # extended wildlife label
    assert classify("suitcase") == "object"
    assert classify("totally-unknown") == "object"


def test_event_bus_pub_sub_and_wildcard() -> None:
    bus = EventBus()
    seen: list[tuple[str, dict]] = []
    star: list[str] = []
    bus.subscribe(TOPIC_DETECTION, lambda t, p: seen.append((t, p)))
    bus.subscribe("*", lambda t, p: star.append(t))

    bus.publish(TOPIC_DETECTION, {"x": 1})
    bus.publish(TOPIC_TRACK_NEW, {"y": 2})

    assert seen == [(TOPIC_DETECTION, {"x": 1})]
    assert star == [TOPIC_DETECTION, TOPIC_TRACK_NEW]


def test_event_bus_isolates_handler_errors() -> None:
    bus = EventBus()
    calls: list[int] = []

    def boom(_t, _p):
        raise RuntimeError("bad subscriber")

    bus.subscribe(TOPIC_DETECTION, boom)
    bus.subscribe(TOPIC_DETECTION, lambda t, p: calls.append(1))
    bus.publish(TOPIC_DETECTION, {})  # must not raise
    assert calls == [1]


def test_persistence_writes_detection_on_track_new(client: TestClient) -> None:
    # `client` triggers app lifespan -> init_db() so the tables exist.
    # Arrival *events* now come from the presence layer; track_new writes the
    # detection + specialized rows only.
    from app.database import SessionLocal
    from app.models.detection import Detection
    from app.services.ai import persistence

    payload = {
        "camera_id": 4242,
        "frame_index": 10,
        "object": {
            "label": "zebra", "object_type": "animal",
            "confidence": 0.91, "bbox": [1.0, 2.0, 30.0, 40.0],
            "track_id": "7",
        },
    }
    persistence._on_track_new(TOPIC_TRACK_NEW, payload)

    db = SessionLocal()
    try:
        det = db.query(Detection).filter(Detection.camera_id == 4242).first()
        assert det is not None and det.label == "zebra" and det.track_id == "7"
    finally:
        db.close()


def test_presence_event_with_dwell(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.models.event import Event
    from app.services.ai import persistence

    persistence._on_presence("presence", {
        "camera_id": 4243, "kind": "left", "object_type": "human",
        "label": "Person", "dwell_seconds": 42, "moved": True, "presence_id": 3,
    })
    db = SessionLocal()
    try:
        evt = db.query(Event).filter(Event.camera_id == 4243).first()
        assert evt is not None and evt.event_type == "Departed"
        assert "42s" in evt.summary and "Person" in evt.summary
    finally:
        db.close()


def test_start_analysis_requires_onboarded_camera(client: TestClient, admin_token: str) -> None:
    # Create a camera that never resolved a stream.
    r = client.post(
        "/api/cameras",
        json={"name": "NA", "ip_address": "127.0.0.1", "port": 1, "onvif_port": None},
        headers=auth(admin_token),
    )
    cam_id = r.json()["id"]
    resp = client.post(f"/api/cameras/{cam_id}/analysis/start", headers=auth(admin_token))
    # 503 if Ultralytics absent, 409 if present-but-not-onboarded. Either is "can't start".
    assert resp.status_code in (409, 503), resp.text


def test_pipeline_stop_then_join_does_not_raise() -> None:
    """Regression: naming the stop flag ``_stop`` shadowed Thread._stop(), so
    join() raised TypeError. Exercise the real start -> stop -> join path."""
    import time

    from app.services.ai.events import EventBus
    from app.services.ai.pipeline import CameraPipeline

    class DummyPipeline(CameraPipeline):
        def run(self) -> None:  # avoid loading a model / opening RTSP
            while not self._stop_event.is_set():
                time.sleep(0.01)

    p = DummyPipeline(1, "rtsp://example/none", EventBus())
    p.start()
    time.sleep(0.05)
    p.stop()
    p.join(timeout=5)  # raised "'Event' object is not callable" before the fix
    assert not p.is_alive()


def test_analysis_status_endpoint(client: TestClient, admin_token: str) -> None:
    r = client.get("/api/analysis/status", headers=auth(admin_token))
    assert r.status_code == 200
    assert isinstance(r.json(), list)
