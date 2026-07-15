"""Event-bus subscriber that persists detections, specialized recognition
results, and semantic events.

On first appearance of a track we write:
  * a ``Detection`` row (the atomic detection),
  * a specialized row per category — ``Vehicle`` (+ ``LicensePlate``),
    ``Animal`` or ``Human`` — populated from Phase 3 recognizer attributes,
  * a human-facing ``Event`` ("Vehicle Arrived: White Car (KDG234M)", …).

Each handler uses its own short-lived session so it is safe to call from
pipeline worker threads.
"""
from __future__ import annotations

import logging
from typing import Any

from app.config import settings
from app.database import SessionLocal
from app.models.detection import (
    Animal,
    Detection,
    Human,
    LicensePlate,
    Vehicle,
)
from app.models.event import Event, Severity
from app.services.ai.events import (
    TOPIC_ACTIVITY,
    TOPIC_DETECTION,
    TOPIC_OBSERVATION,
    TOPIC_PRESENCE,
    TOPIC_RECOGNITION,
    TOPIC_TRACK_NEW,
    EventBus,
)
from app.services.ai.recognition.vehicle_class import plate_type_for
from app.services.ai.taxonomy import APPEARANCE_EVENT

logger = logging.getLogger(__name__)

_ELEVATED = {"animal"}


def resolve_direction(dx, dy, inbound_motion: str | None) -> str | None:
    """Label a pass Entering/Exiting from its net on-screen displacement.

    ``inbound_motion`` is the screen direction (up/down/left/right) a vehicle
    moves when entering. Image y grows downward, so 'down' means dy > 0. Returns
    None when uncalibrated, when motion is too small, or when the dominant axis
    of travel isn't the configured one (e.g. cross-traffic)."""
    if not inbound_motion or dx is None or dy is None:
        return None
    inbound = inbound_motion.strip().lower()
    if inbound in ("up", "down"):
        comp, other, sign = dy, dx, (1 if inbound == "down" else -1)
    elif inbound in ("left", "right"):
        comp, other, sign = dx, dy, (1 if inbound == "right" else -1)
    else:
        return None
    if abs(comp) < settings.ai_direction_min_px or abs(comp) < abs(other):
        return None
    return "Entering" if (comp * sign) > 0 else "Exiting"


def _write_detection(payload: dict[str, Any]) -> None:
    obj = payload["object"]
    bx, by, bw, bh = obj["bbox"]
    db = SessionLocal()
    try:
        db.add(
            Detection(
                camera_id=payload["camera_id"],
                track_id=obj.get("track_id"),
                object_type=obj["object_type"],
                label=obj["label"],
                confidence=obj["confidence"],
                bbox_x=bx, bbox_y=by, bbox_w=bw, bbox_h=bh,
                attributes={
                    "frame_index": payload.get("frame_index"),
                    **(obj.get("attributes") or {}),
                },
            )
        )
        db.commit()
    finally:
        db.close()


def _persist_specialized(obj: dict[str, Any]) -> str:
    """Write the category-specific row(s). Returns a short descriptor for the
    event summary (e.g. 'White Car (KDG234M)')."""
    attrs = obj.get("attributes") or {}
    track_id = obj.get("track_id")
    obj_type = obj["object_type"]
    db = SessionLocal()
    try:
        if obj_type == "vehicle":
            vehicle = Vehicle(
                track_id=track_id,
                vehicle_type=attrs.get("vehicle_type"),
                color=attrs.get("color"),
                color_confidence=attrs.get("color_confidence"),
                has_trailer=attrs.get("has_trailer"),
                make=attrs.get("make"),
                model=attrs.get("model"),
                year_estimate=attrs.get("year_estimate"),
                classification=attrs.get("classification"),
                attributes=attrs,
            )
            db.add(vehicle)
            db.flush()
            descriptor_bits = [b for b in (attrs.get("color"), attrs.get("vehicle_type") or obj["label"]) if b]
            descriptor = " ".join(descriptor_bits) or obj["label"]
            if attrs.get("plate_text"):
                db.add(
                    LicensePlate(
                        vehicle_id=vehicle.id,
                        plate_text=attrs["plate_text"],
                        country=attrs.get("plate_country"),
                        ocr_confidence=attrs.get("plate_confidence"),
                    )
                )
                descriptor += f" ({attrs['plate_text']})"
            db.commit()
            return descriptor

        if obj_type == "animal":
            species = attrs.get("species") or obj["label"]
            db.add(
                Animal(track_id=track_id, species=species, confidence=obj["confidence"], attributes=attrs)
            )
            db.commit()
            return species

        if obj_type == "human":
            db.add(
                Human(
                    track_id=track_id,
                    activity=attrs.get("activity"),
                    confidence=obj["confidence"],
                    attributes=attrs,
                )
            )
            db.commit()
            return "person"

        return obj["label"]
    finally:
        db.close()


def _on_track_new(_topic: str, payload: dict[str, Any]) -> None:
    """Persist the detection + specialized recognition rows for a new track.
    Arrival/dwell *events* are owned by the presence layer (_on_presence) so the
    same object isn't logged repeatedly when the tracker churns its ID."""
    obj = payload["object"]
    _write_detection(payload)
    _persist_specialized(obj)


_PRESENCE_EVENT = {
    "arrived": ("Arrived", "arrived"),
    "moved": ("Moved", "moved"),
    "left": ("Departed", "left"),
}


def _on_presence(_topic: str, payload: dict[str, Any]) -> None:
    """One event per presence transition (arrived / moved / left) — deduped, with
    dwell time, so a stationary object is counted once, not re-counted."""
    kind = payload.get("kind")
    spec = _PRESENCE_EVENT.get(kind)
    if spec is None:
        return
    event_type, verb = spec
    label = payload.get("label") or "object"  # already display-ready (colour/plate)
    obj_type = payload.get("object_type")
    dwell = payload.get("dwell_seconds") or 0
    moved = payload.get("moved")

    # Faces are transient and churn fast (people walk past constantly). Log them ONCE, on first-seen
    # — skip the move/depart events — otherwise arrive/move/depart floods the stream & the DB.
    if obj_type == "face" and kind != "arrived":
        return

    if kind == "arrived":
        summary = f"{label} {verb}"
    elif kind == "moved":
        summary = f"{label} {verb} (dwell {dwell:g}s)"
    else:  # left
        summary = f"{label} {verb} after {dwell:g}s"

    severity = Severity.WARNING if obj_type in _ELEVATED else Severity.INFO
    db = SessionLocal()
    try:
        db.add(
            Event(
                camera_id=payload.get("camera_id"),
                event_type=event_type,
                severity=severity,
                summary=summary,
                payload={"presence_id": payload.get("presence_id"), "object_type": obj_type,
                         "label": payload.get("label"), "dwell_seconds": dwell, "moved": moved,
                         # Structured recognition attributes so downstream consumers
                         # (e.g. NaturePaaS Live Events) read fields, not label strings.
                         "plate": payload.get("plate"), "plate_country": payload.get("plate_country"),
                         "color": payload.get("color"), "vehicle_type": payload.get("vehicle_type"),
                         "make": payload.get("make"), "model": payload.get("model"),
                         "year_estimate": payload.get("year_estimate"),
                         "body_style": payload.get("body_style"),
                         "classification": payload.get("classification"),
                         "has_trailer": payload.get("has_trailer"),
                         "snapshot_url": payload.get("snapshot_url"),
                         "entered_at": payload.get("entered_at")},
            )
        )
        # A departing vehicle becomes a 'gate pass' record for downstream systems.
        if kind == "left" and obj_type == "vehicle":
            _record_vehicle_pass(db, payload, dwell)
        db.commit()
    finally:
        db.close()


def _record_vehicle_pass(db, payload: dict[str, Any], dwell: float) -> None:
    from datetime import datetime, timezone

    from app.models.camera import Camera
    from app.models.detection import VehiclePass

    cam = db.get(Camera, payload["camera_id"]) if payload.get("camera_id") else None
    entered = payload.get("entered_at")
    entered_at = (datetime.fromtimestamp(entered, tz=timezone.utc).replace(tzinfo=None)
                  if entered else None)
    role = cam.role if cam else "generic"
    # Gate cameras yield authoritative entry/exit; parking cameras are advisory.
    pass_type = {
        "entry_gate": "entry", "exit_gate": "exit",
        "parking_entry": "parking", "parking_exit": "parking",
    }.get(role, "pass")
    # Direction: prefer the measured travel direction; fall back to the camera's
    # static label. Speed: only when the camera is calibrated (else leave null).
    direction = resolve_direction(
        payload.get("dx"), payload.get("dy"), cam.inbound_motion if cam else None
    ) or (cam.direction if cam else None)
    mpp = cam.meters_per_pixel if cam else None
    speed_px_s = payload.get("speed_px_s")
    speed_kmh = (round(speed_px_s * mpp * 3.6, 1)
                 if (mpp and speed_px_s) else None)
    db.add(VehiclePass(
        camera_id=payload.get("camera_id"),
        camera_name=cam.name if cam else None,
        location=cam.location if cam else None,
        camera_role=role,
        pass_type=pass_type,
        direction=direction,
        plate_text=payload.get("plate"),
        plate_country=payload.get("plate_country"),
        color=payload.get("color"),
        vehicle_type=payload.get("vehicle_type"),
        make=payload.get("make"),
        model=payload.get("model"),
        year_estimate=payload.get("year_estimate"),
        body_style=payload.get("body_style"),
        classification=payload.get("classification"),
        speed_kmh=speed_kmh,
        has_trailer=payload.get("has_trailer"),
        dwell_seconds=round(float(dwell), 1),
        entered_at=entered_at,
        exited_at=datetime.now(timezone.utc).replace(tzinfo=None),
    ))


def _on_detection(_topic: str, payload: dict[str, Any]) -> None:
    n = settings.ai_persist_every_n_frames
    if n and payload.get("frame_index", 0) % n == 0:
        _write_detection(payload)


def _on_recognition(_topic: str, payload: dict[str, Any]) -> None:
    """Attach async recognition results — plate OCR and/or make/model/body-style —
    to an already-stored vehicle, located by track_id."""
    attrs = payload.get("attributes") or {}
    track_id = payload.get("track_id")
    has_plate = bool(attrs.get("plate_text"))
    has_class = bool(attrs.get("make") or attrs.get("model") or attrs.get("body_style"))
    if not track_id or not (has_plate or has_class):
        return

    db = SessionLocal()
    try:
        vehicle = (
            db.query(Vehicle)
            .filter(Vehicle.track_id == track_id)
            .order_by(Vehicle.id.desc())
            .first()
        )
        if has_class:
            _apply_classification(db, vehicle, track_id, attrs, payload)
        if has_plate:
            _apply_plate(db, vehicle, track_id, attrs, payload)
        db.commit()
    finally:
        db.close()


def _apply_classification(db, vehicle, track_id: str, attrs: dict, payload: dict) -> None:
    """Update the vehicle's make/model/year (+ attributes) and log an identity event."""
    if vehicle is not None:
        if attrs.get("make"):
            vehicle.make = attrs["make"]
        if attrs.get("model"):
            vehicle.model = attrs["model"]
        if attrs.get("year_estimate"):
            vehicle.year_estimate = attrs["year_estimate"]
        merged = dict(vehicle.attributes or {})
        merged.update(attrs)
        vehicle.attributes = merged
    name = " ".join(x for x in (attrs.get("make"), attrs.get("model")) if x)
    if not name and attrs.get("body_style"):
        name = attrs["body_style"]
    if not name:
        return
    extra = f" ({attrs['body_style']})" if attrs.get("body_style") and name != attrs["body_style"] else ""
    db.add(Event(
        camera_id=payload.get("camera_id"),
        event_type="Vehicle Identified",
        severity=Severity.INFO,
        summary=f"Vehicle Identified: {name}{extra}",
        payload={"track_id": track_id, **attrs},
    ))


def _apply_plate(db, vehicle, track_id: str, attrs: dict, payload: dict) -> None:
    """Keep ONE plate per vehicle. The pipeline sends a voted, country-corrected
    consensus, so a CHANGED spelling always wins (it's a re-identification); a repeat
    of the same spelling just holds the highest confidence."""
    plate_text = attrs["plate_text"]
    new_conf = float(attrs.get("plate_confidence") or 0.0)
    plate = None
    if vehicle is not None:
        plate = (
            db.query(LicensePlate)
            .filter(LicensePlate.vehicle_id == vehicle.id)
            .order_by(LicensePlate.id.desc())
            .first()
        )
    if (plate is not None and plate.plate_text == plate_text
            and new_conf <= (plate.ocr_confidence or 0.0)):
        return  # same spelling, no better confidence — nothing to do

    if plate is None:
        plate = LicensePlate(vehicle_id=vehicle.id if vehicle else None)
        db.add(plate)
    plate.plate_text = plate_text
    plate.country = attrs.get("plate_country")
    plate.ocr_confidence = new_conf

    # A plate-prefix class (GK -> Government, CD/UN -> Diplomatic) is the
    # highest-trust signal: stamp the vehicle's class and the plate's type.
    cls = attrs.get("classification")
    if cls:
        if vehicle is not None:
            vehicle.classification = cls
        ptype = plate_type_for(cls)
        if ptype:
            plate.plate_type = ptype

    # Fold plate info onto the vehicle's attributes for searchability.
    descriptor = plate_text
    if vehicle is not None:
        merged = dict(vehicle.attributes or {})
        merged.update(attrs)
        vehicle.attributes = merged
        bits = [b for b in (vehicle.color, vehicle.vehicle_type) if b]
        if bits:
            descriptor = f"{plate_text} ({' '.join(bits)})"

    # Surface the (best-so-far) plate as an event for the live feed/log.
    country = attrs.get("plate_country")
    db.add(Event(
        camera_id=payload.get("camera_id"),
        event_type="Plate Recognised",
        severity=Severity.INFO,
        summary=f"Plate Recognised: {descriptor}" + (f" - {country}" if country else ""),
        payload={"track_id": track_id, **attrs},
    ))


# Generic event types per activity (the summary carries the actual object label,
# so these stay class-agnostic — a "still" chair isn't an "Animal Still").
_ACTIVITY_VERB = {
    "walking": "Walking", "running": "Running", "standing": "Standing",
    "moving": "Moving", "stopped": "Stopped",
    "riding": "Riding", "stationary": "Stationary", "still": "Idle",
}


def _on_activity(_topic: str, payload: dict[str, Any]) -> None:
    """Persist an activity-change event (behaviour history)."""
    act = payload.get("activity")
    if not act:
        return
    obj_type = payload.get("object_type")
    if obj_type == "face":
        return  # faces have no meaningful activity — skip the Idle/Standing/Moving noise
    # label is the presence identity, already display-ready (e.g. "Person #3 (in blue)").
    descriptor = payload.get("label") or "Object"
    event_type = _ACTIVITY_VERB.get(act, "Activity")

    db = SessionLocal()
    try:
        db.add(
            Event(
                camera_id=payload.get("camera_id"),
                event_type=event_type,
                severity=Severity.INFO,
                summary=f"{descriptor}: {act}",
                payload={"track_id": payload.get("track_id"), "activity": act,
                         "object_type": obj_type, "label": descriptor},
            )
        )
        db.commit()
    finally:
        db.close()


def _on_observation(_topic: str, payload: dict[str, Any]) -> None:
    """Persist a scene module's periodic metric samples (Observation rows) and, for
    an intrusion, a WARNING Event so it surfaces in the live feed/alerts."""
    from datetime import datetime, timezone

    from app.models.observation import Observation

    cam_id = payload.get("camera_id")
    scene = payload.get("scene_type") or "generic"
    ts = payload.get("observed_at")
    observed_at = (datetime.fromtimestamp(ts, tz=timezone.utc).replace(tzinfo=None)
                   if ts else datetime.now(timezone.utc).replace(tzinfo=None))
    db = SessionLocal()
    try:
        for m in payload.get("metrics") or []:
            db.add(Observation(
                camera_id=cam_id, scene_type=scene,
                metric=m.get("metric", "value"), label=m.get("label"),
                value=float(m.get("value") or 0.0), observed_at=observed_at,
                payload=m.get("payload"),
            ))
        intrusion = payload.get("intrusion")
        if intrusion:
            db.add(Event(
                camera_id=cam_id, event_type="Intrusion", severity=Severity.WARNING,
                summary=f"Intrusion in {scene}: {', '.join(intrusion)}",
                payload={"scene_type": scene, "intrusion": intrusion},
            ))
        db.commit()
    finally:
        db.close()


def register(bus: EventBus) -> None:
    bus.subscribe(TOPIC_TRACK_NEW, _on_track_new)
    bus.subscribe(TOPIC_DETECTION, _on_detection)
    bus.subscribe(TOPIC_RECOGNITION, _on_recognition)
    bus.subscribe(TOPIC_ACTIVITY, _on_activity)
    bus.subscribe(TOPIC_PRESENCE, _on_presence)
    bus.subscribe(TOPIC_OBSERVATION, _on_observation)
