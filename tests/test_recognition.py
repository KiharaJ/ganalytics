"""Tests for Phase 3 specialized recognition (no model downloads needed)."""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.services.ai.detector.base import TrackedObject
from app.services.ai.recognition.animal import AnimalSpeciesRecognizer
from app.services.ai.recognition.color import VehicleColorRecognizer
from app.services.ai.recognition.plate import _guess_country, _looks_like_plate
from app.services.ai.recognition.registry import build_recognizers
from app.services.ai.recognition.vehicle import VehicleTypeRecognizer


def _obj(label: str, object_type: str) -> TrackedObject:
    return TrackedObject(
        label=label, object_type=object_type, confidence=0.9,
        bbox=(0, 0, 40, 40), track_id="1",
    )


def _solid_bgr(b: int, g: int, r: int) -> np.ndarray:
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    img[:, :] = (b, g, r)
    return img


def test_color_recognizer_primary_colors() -> None:
    rec = VehicleColorRecognizer()
    assert rec.recognize(_solid_bgr(0, 0, 220), _obj("car", "vehicle"))["color"] == "Red"
    assert rec.recognize(_solid_bgr(220, 0, 0), _obj("car", "vehicle"))["color"] == "Blue"
    assert rec.recognize(_solid_bgr(255, 255, 255), _obj("car", "vehicle"))["color"] == "White"
    assert rec.recognize(_solid_bgr(0, 0, 0), _obj("car", "vehicle"))["color"] == "Black"


def test_color_recognizer_applies_to_all() -> None:
    # Colour helps identify any object (vehicle, person, ball, …), not just cars.
    rec = VehicleColorRecognizer()
    assert rec.applies_to("vehicle") is True
    assert rec.applies_to("human") is True
    assert rec.applies_to("object") is True


def test_vehicle_type_mapping() -> None:
    rec = VehicleTypeRecognizer()
    assert rec.recognize(None, _obj("truck", "vehicle"))["vehicle_type"] == "Truck"
    assert rec.recognize(None, _obj("bus", "vehicle"))["vehicle_type"] == "Bus"
    assert rec.recognize(None, _obj("car", "vehicle"))["vehicle_type"] == "Car"


def test_animal_species_mapping() -> None:
    rec = AnimalSpeciesRecognizer()
    assert rec.recognize(None, _obj("zebra", "animal"))["species"] == "Zebra"


def test_plate_detector_factory_falls_back_to_contour(monkeypatch) -> None:
    # Force the no-model path (don't trigger an ONNX download in tests) and
    # confirm the dependency-free contour localizer is the fallback.
    import app.services.ai.recognition.plate_detector as pd

    monkeypatch.setattr(pd, "open_image_models_available", lambda: False)
    monkeypatch.setattr(pd.settings, "ai_plate_model", None, raising=False)
    pd._detector = None
    try:
        assert isinstance(pd.get_plate_detector(), pd.ContourPlateDetector)
    finally:
        pd._detector = None  # don't leak the cached detector to other tests


def test_contour_plate_detector_localizes_plate() -> None:
    import cv2
    import numpy as np

    from app.services.ai.recognition.plate_detector import ContourPlateDetector

    # Synthetic "vehicle" crop with a white plate rectangle of black characters.
    img = np.full((150, 200, 3), 120, np.uint8)
    cv2.rectangle(img, (60, 95), (150, 120), (235, 235, 235), -1)
    for bx in range(66, 146, 12):
        cv2.rectangle(img, (bx, 100), (bx + 5, 116), (20, 20, 20), -1)

    boxes = ContourPlateDetector().detect(img)
    assert isinstance(boxes, list)
    assert all(len(b) == 4 and all(isinstance(v, int) for v in b) for b in boxes)
    # At least one candidate should have a plate-like (wide) aspect ratio.
    assert any(2.0 <= b[2] / max(b[3], 1) <= 6.5 for b in boxes)


def test_plate_heuristics() -> None:
    assert _looks_like_plate("KDG234M") is True
    assert _looks_like_plate("ABCDEF") is False   # no digit
    assert _looks_like_plate("123456") is False   # no letter
    assert _guess_country("KDG234M") == "Kenya"
    assert _guess_country("T123ABC") == "Tanzania"


def test_activity_thresholds() -> None:
    from app.services.ai.pipeline import _activity_for

    # Humans: standing / walking / running.
    assert _activity_for("human", "person", 0.0) == "standing"
    assert _activity_for("human", "person", 20.0) == "walking"
    assert _activity_for("human", "person", 100.0) == "running"
    # Vehicles, bicycles, animals: moving vs stationary variants.
    assert _activity_for("vehicle", "car", 0.0) == "stopped"
    assert _activity_for("vehicle", "car", 50.0) == "moving"
    assert _activity_for("vehicle", "bicycle", 50.0) == "riding"
    assert _activity_for("animal", "zebra", 50.0) == "moving"
    # No motion history yet -> no activity.
    assert _activity_for("human", "person", None) is None


def test_registry_includes_core_recognizers() -> None:
    names = {r.name for r in build_recognizers()}
    assert {"vehicle_type", "animal_species", "color", "trailer"} <= names


def test_registry_excludes_classifier_without_model(monkeypatch) -> None:
    # Make/model + body-style stay dormant until a model file is configured.
    # Force the unconfigured state so the test is independent of the local .env
    # (which may point at a real model on a developer machine).
    from app.config import settings
    from app.services.ai.recognition import classifier as C

    for attr in ("ai_makemodel_model", "ai_makemodel_labels", "ai_body_style_model",
                 "ai_body_style_labels", "ai_brand_model", "ai_brand_labels"):
        monkeypatch.setattr(settings, attr, None, raising=False)
    C.reset_classifiers()
    try:
        names = {r.name for r in build_recognizers()}
        assert "vehicle_classifier" not in names
    finally:
        C.reset_classifiers()  # don't leak the unconfigured classifiers to other tests


class _FakeClassifier:
    """Stub for the ONNX backend so wiring is tested without real weights."""

    def __init__(self, label: str, conf: float, p2: float = 0.0) -> None:
        self._label, self._conf, self._p2 = label, conf, p2

    def available(self) -> bool:
        return True

    def classify(self, crop):
        return self._label, self._conf

    def classify2(self, crop):
        return self._label, self._conf, self._p2


def test_parse_make_model_label() -> None:
    from app.services.ai.recognition.classifier import parse_make_model

    assert parse_make_model("Toyota|Land Cruiser Prado|2015") == ("Toyota", "Land Cruiser Prado", 2015)
    assert parse_make_model("Toyota|Hilux") == ("Toyota", "Hilux", None)
    assert parse_make_model("Nissan Note") == ("Nissan", "Note", None)
    assert parse_make_model("") == (None, None, None)


def test_classifier_unavailable_without_model() -> None:
    from app.services.ai.recognition.classifier import OnnxImageClassifier

    assert OnnxImageClassifier(None, None).available() is False
    assert OnnxImageClassifier("/no/such.onnx", "/no/such.json").available() is False


def test_vehicle_classifier_recognizer(monkeypatch) -> None:
    import app.services.ai.recognition.vehicle_classifier as vc

    monkeypatch.setattr(vc, "get_make_model_classifier",
                        lambda: _FakeClassifier("Toyota|Land Cruiser Prado|2015", 0.97))
    monkeypatch.setattr(vc, "get_body_style_classifier",
                        lambda: _FakeClassifier("SUV", 0.91))

    assert vc.vehicle_classifier_available() is True
    out = vc.VehicleClassifierRecognizer().recognize(_solid_bgr(10, 10, 10), _obj("car", "vehicle"))
    assert out["make"] == "Toyota" and out["model"] == "Land Cruiser Prado"
    assert out["year_estimate"] == 2015 and out["model_confidence"] == 0.97
    assert out["body_style"] == "SUV" and out["body_style_confidence"] == 0.91


def test_brand_classifier_fills_make_from_logo(monkeypatch) -> None:
    import app.services.ai.recognition.vehicle_classifier as vc

    # Fine make/model net can't commit (returns nothing); brand-from-logo rescues make.
    monkeypatch.setattr(vc, "get_make_model_classifier", lambda: None)
    monkeypatch.setattr(vc, "get_body_style_classifier", lambda: None)
    monkeypatch.setattr(vc, "get_brand_classifier", lambda: _FakeClassifier("Toyota", 0.88))

    assert vc.vehicle_classifier_available() is True
    out = vc.VehicleClassifierRecognizer().recognize(_solid_bgr(8, 8, 8), _obj("car", "vehicle"))
    assert out["make"] == "Toyota" and out["make_basis"] == "logo"
    assert out["make_confidence"] == 0.88 and "model" not in out


def test_brand_margin_gate(monkeypatch) -> None:
    import app.services.ai.recognition.vehicle_classifier as vc

    monkeypatch.setattr(vc, "get_make_model_classifier", lambda: None)
    monkeypatch.setattr(vc, "get_body_style_classifier", lambda: None)
    rec = vc.VehicleClassifierRecognizer()

    # Clear leader (0.42 vs 0.11 = 3.8x) -> accepted, though below an absolute 0.45.
    monkeypatch.setattr(vc, "get_brand_classifier", lambda: _FakeClassifier("Toyota", 0.42, 0.11))
    assert rec.recognize(_solid_bgr(8, 8, 8), _obj("car", "vehicle")).get("make") == "Toyota"
    # Flat distribution (0.40 vs 0.30 = 1.3x) -> rejected by the margin rule.
    monkeypatch.setattr(vc, "get_brand_classifier", lambda: _FakeClassifier("Toyota", 0.40, 0.30))
    assert "make" not in rec.recognize(_solid_bgr(8, 8, 8), _obj("car", "vehicle"))
    # Low absolute confidence -> rejected by min_conf.
    monkeypatch.setattr(vc, "get_brand_classifier", lambda: _FakeClassifier("Toyota", 0.20, 0.02))
    assert "make" not in rec.recognize(_solid_bgr(8, 8, 8), _obj("car", "vehicle"))


def test_make_model_preferred_over_brand(monkeypatch) -> None:
    import app.services.ai.recognition.vehicle_classifier as vc

    # When the fine net IS confident, its make+model wins; brand doesn't override.
    monkeypatch.setattr(vc, "get_make_model_classifier",
                        lambda: _FakeClassifier("Toyota|Hilux|2018", 0.9))
    monkeypatch.setattr(vc, "get_body_style_classifier", lambda: None)
    monkeypatch.setattr(vc, "get_brand_classifier", lambda: _FakeClassifier("Nissan", 0.9))
    out = vc.VehicleClassifierRecognizer().recognize(_solid_bgr(8, 8, 8), _obj("car", "vehicle"))
    assert out["make"] == "Toyota" and out["model"] == "Hilux"
    assert out["make_basis"] == "make_model"  # brand did not override


def test_vehicle_classifier_rejects_low_confidence(monkeypatch) -> None:
    import app.services.ai.recognition.vehicle_classifier as vc

    # Below ai_classifier_min_conf (0.45) -> nothing is asserted.
    monkeypatch.setattr(vc, "get_make_model_classifier",
                        lambda: _FakeClassifier("Toyota|Vitz", 0.10))
    monkeypatch.setattr(vc, "get_body_style_classifier", lambda: None)
    assert vc.VehicleClassifierRecognizer().recognize(_solid_bgr(9, 9, 9), _obj("car", "vehicle")) == {}


def test_classify_vehicle_rules() -> None:
    from app.services.ai.recognition.vehicle_class import classify_vehicle, plate_type_for

    # Plate-prefix rules (highest trust).
    assert classify_vehicle(plate_text="GKA 123A")["classification"] == "Government"
    assert classify_vehicle(plate_text="CD 45 K")["classification"] == "Diplomatic"
    assert classify_vehicle(plate_text="UN 1234")["classification"] == "Diplomatic"
    # Plate beats a conflicting body label (a GK truck is still Government).
    assert classify_vehicle(label="truck", plate_text="GK123A")["classification"] == "Government"
    # Detector / open-vocab label map.
    assert classify_vehicle(label="bus")["classification"] == "Bus"
    assert classify_vehicle(label="ambulance")["classification"] == "Emergency"
    assert classify_vehicle(label="excavator")["classification"] == "Construction"
    assert classify_vehicle(label="tractor")["classification"] == "Agricultural"
    # Branding hook.
    assert classify_vehicle(branding="City Taxi Co")["classification"] == "Taxi"
    # Ordinary car -> no class asserted.
    assert classify_vehicle(label="car", plate_text="KDG234M") == {}
    # plate_type mapping for the plate-derived classes.
    assert plate_type_for("Government") == "government"
    assert plate_type_for("Diplomatic") == "diplomatic"
    assert plate_type_for("Bus") is None


def test_taxonomy_treats_machinery_as_vehicle() -> None:
    from app.services.ai.taxonomy import classify

    for label in ("excavator", "tractor", "ambulance", "fire truck", "van", "matatu"):
        assert classify(label) == "vehicle", label
    assert classify("zebra") == "animal"
    assert classify("backpack") == "object"


def test_presence_snapshot_includes_classification() -> None:
    from app.services.ai.dwell import Presence
    from app.services.ai.events import EventBus
    from app.services.ai.pipeline import CameraPipeline

    pl = CameraPipeline(1, "rtsp://x", EventBus())
    pr = Presence(pid=1, object_type="vehicle", label="car", first_seen=0.0, last_seen=1.0,
                  first_centroid=(10, 10), last_bbox=(0, 0, 40, 30), track_ids={"t1"})
    pl._dwell.presences[1] = pr
    pl._color_by_track["t1"] = "White"
    pl._make_by_track["t1"] = "Toyota"
    pl._model_by_track["t1"] = "Land Cruiser Prado"
    pl._year_by_track["t1"] = 2015
    pl._bodystyle_by_track["t1"] = "SUV"

    item = pl._build_presence_snapshot(2.0)["active"][0]
    assert item["make"] == "Toyota" and item["model"] == "Land Cruiser Prado"
    assert item["year_estimate"] == 2015 and item["body_style"] == "SUV"
    assert item["color"] == "White"
    # The text label also folds make/model in (used by events + alerts).
    assert "Toyota Land Cruiser Prado" in item["label"]


def test_recognition_attaches_make_model(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.models.detection import Vehicle
    from app.models.event import Event
    from app.services.ai import persistence

    # Vehicle persists first (sync) without an identity.
    persistence._on_track_new("track_new", {
        "camera_id": 7200, "frame_index": 1,
        "object": {"label": "car", "object_type": "vehicle", "confidence": 0.9,
                   "bbox": [0, 0, 60, 40], "track_id": "mm1",
                   "attributes": {"color": "White", "vehicle_type": "Car"}},
    })
    # Async classifier result arrives later and identifies it.
    persistence._on_recognition("recognition", {
        "camera_id": 7200, "track_id": "mm1",
        "attributes": {"make": "Toyota", "model": "Land Cruiser Prado", "year_estimate": 2015,
                       "model_confidence": 0.96, "body_style": "SUV", "body_style_confidence": 0.9},
    })
    db = SessionLocal()
    try:
        v = db.query(Vehicle).filter(Vehicle.track_id == "mm1").first()
        assert v.make == "Toyota" and v.model == "Land Cruiser Prado" and v.year_estimate == 2015
        assert (v.attributes or {}).get("body_style") == "SUV"
        evt = (db.query(Event).filter(Event.event_type == "Vehicle Identified")
               .order_by(Event.id.desc()).first())
        assert evt is not None
        assert "Toyota Land Cruiser Prado" in evt.summary and "SUV" in evt.summary
    finally:
        db.close()


def test_trailer_recognizer_geometry() -> None:
    from app.services.ai.recognition.trailer import TrailerRecognizer

    rec = TrailerRecognizer()

    def car(w: int, h: int) -> TrackedObject:
        return TrackedObject(label="car", object_type="vehicle", confidence=0.9,
                             bbox=(0, 0, w, h), track_id="1")

    # Long-and-low box (car + trailer) trips it; a normal box does not.
    assert rec.recognize(None, car(120, 30))["has_trailer"] is True   # ratio 4.0
    assert rec.recognize(None, car(50, 40))["has_trailer"] is False    # ratio 1.25
    # Buses are long by nature -> recognizer stays silent (no false positive).
    bus = TrackedObject(label="bus", object_type="vehicle", confidence=0.9,
                        bbox=(0, 0, 120, 30), track_id="2")
    assert rec.recognize(None, bus) == {}
    # Degenerate box -> no assertion.
    assert rec.recognize(None, car(120, 0)) == {}


def test_resolve_direction() -> None:
    from app.services.ai.persistence import resolve_direction

    # Image y grows downward: 'down' inbound -> dy>0 means Entering.
    assert resolve_direction(2, 60, "down") == "Entering"
    assert resolve_direction(2, -60, "down") == "Exiting"
    assert resolve_direction(-60, 3, "left") == "Entering"
    assert resolve_direction(60, 3, "left") == "Exiting"
    assert resolve_direction(60, 3, "right") == "Entering"
    # Uncalibrated, sub-threshold, or cross-axis travel -> no direction.
    assert resolve_direction(2, 60, None) is None
    assert resolve_direction(2, 5, "down") is None           # too little motion
    assert resolve_direction(80, 10, "down") is None         # crosses the axis


def test_persistence_creates_vehicle_plate_and_animal(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.models.detection import Animal, LicensePlate, Vehicle
    from app.services.ai import persistence

    persistence._on_track_new("track_new", {
        "camera_id": 7001, "frame_index": 3,
        "object": {
            "label": "car", "object_type": "vehicle", "confidence": 0.88,
            "bbox": [0, 0, 50, 30], "track_id": "v9",
            "attributes": {
                "color": "White", "color_confidence": 0.8, "vehicle_type": "Car",
                "plate_text": "KDG234M", "plate_country": "Kenya", "plate_confidence": 0.7,
            },
        },
    })
    persistence._on_track_new("track_new", {
        "camera_id": 7001, "frame_index": 4,
        "object": {
            "label": "zebra", "object_type": "animal", "confidence": 0.77,
            "bbox": [0, 0, 50, 30], "track_id": "a3",
            "attributes": {"species": "Zebra"},
        },
    })

    db = SessionLocal()
    try:
        v = db.query(Vehicle).filter(Vehicle.track_id == "v9").first()
        assert v is not None and v.color == "White" and v.vehicle_type == "Car"
        p = db.query(LicensePlate).filter(LicensePlate.vehicle_id == v.id).first()
        assert p is not None and p.plate_text == "KDG234M" and p.country == "Kenya"
        a = db.query(Animal).filter(Animal.track_id == "a3").first()
        assert a is not None and a.species == "Zebra"
    finally:
        db.close()


def test_activity_event_persisted(client: TestClient) -> None:
    from app.database import SessionLocal
    from app.models.event import Event
    from app.services.ai import persistence

    persistence._on_activity("activity", {
        "camera_id": 7300, "track_id": "act1", "object_type": "vehicle",
        "label": "Red Car (KDX704C)", "activity": "stopped",  # presence identity
    })
    db = SessionLocal()
    try:
        evt = (
            db.query(Event)
            .filter(Event.camera_id == 7300, Event.event_type == "Stopped")
            .first()
        )
        assert evt is not None
        assert "KDX704C" in (evt.summary or "") and "stopped" in (evt.summary or "")
    finally:
        db.close()


def test_async_recognition_attaches_plate_to_vehicle(client: TestClient) -> None:
    """Detections/vehicles persist immediately (sync); plate OCR arrives later
    via TOPIC_RECOGNITION and links to the existing vehicle by track_id."""
    from app.database import SessionLocal
    from app.models.detection import LicensePlate, Vehicle
    from app.services.ai import persistence

    # Sync appearance — vehicle persists WITHOUT a plate.
    persistence._on_track_new("track_new", {
        "camera_id": 7100, "frame_index": 1,
        "object": {
            "label": "car", "object_type": "vehicle", "confidence": 0.9,
            "bbox": [0, 0, 60, 40], "track_id": "vp1",
            "attributes": {"color": "Blue", "vehicle_type": "Car"},
        },
    })
    db = SessionLocal()
    try:
        v = db.query(Vehicle).filter(Vehicle.track_id == "vp1").first()
        assert v is not None
        assert db.query(LicensePlate).filter(LicensePlate.vehicle_id == v.id).count() == 0
    finally:
        db.close()

    # Async OCR result arrives later and attaches the plate.
    persistence._on_recognition("recognition", {
        "camera_id": 7100, "track_id": "vp1",
        "attributes": {"plate_text": "KBZ123A", "plate_country": "Kenya", "plate_confidence": 0.6},
    })
    db = SessionLocal()
    try:
        from app.models.event import Event

        v = db.query(Vehicle).filter(Vehicle.track_id == "vp1").first()
        plate = db.query(LicensePlate).filter(LicensePlate.vehicle_id == v.id).first()
        assert plate is not None and plate.plate_text == "KBZ123A"
        # A "Plate Recognised" event is emitted so the plate shows in the feed.
        evt = (
            db.query(Event)
            .filter(Event.event_type == "Plate Recognised")
            .order_by(Event.id.desc())
            .first()
        )
        assert evt is not None and "KBZ123A" in (evt.summary or "")
    finally:
        db.close()
