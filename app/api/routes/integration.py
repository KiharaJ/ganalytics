"""Integration API — stable, structured endpoints for external systems
(e.g. NaturePaaS ticketing) to consume AVAP's detections.

Three feeds:
  * /state           — what is happening right now at a camera (live snapshot)
  * /vehicle-passes  — gate-pass log (one row per vehicle, for ticketing)
  * /events          — incremental event stream (poll with ?since=cursor)

All timestamps are UTC ISO-8601 with a 'Z' suffix so consumers parse them
unambiguously.
"""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.database import get_db
from app.models.detection import VehiclePass
from app.models.event import Event
from app.models.user import User
from app.services.ai import get_manager
from app.services.analytics import parse_dt

router = APIRouter(prefix="/api/integration", tags=["integration"])


def _utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


@router.get("/state")
def state(
    camera_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> dict:
    """Live snapshot: objects currently present (with identity + dwell) and counts."""
    from app.models.camera import Camera

    cam = db.get(Camera, camera_id)
    snap = get_manager().presences(camera_id) or {
        "active": [], "counts": {}, "people_present": 0, "total_present": 0,
        "people_total": 0, "totals": {},
    }
    return {
        "camera_id": camera_id,
        "camera_name": cam.name if cam else None,
        "location": cam.location if cam else None,
        "role": cam.role if cam else None,
        "advisory": bool(cam and cam.role in ("parking_entry", "parking_exit")),
        "analysing": get_manager().is_running(camera_id),
        "as_of": _utc(datetime.now(timezone.utc)),
        **snap,
    }


def _pass_dict(r: VehiclePass) -> dict:
    return {
        "id": r.id, "pass_type": r.pass_type, "camera_role": r.camera_role,
        "camera_id": r.camera_id, "camera_name": r.camera_name, "location": r.location,
        "direction": r.direction,
        "plate_text": r.plate_text, "plate_country": r.plate_country,
        "color": r.color, "vehicle_type": r.vehicle_type,
        "make": r.make, "model": r.model, "year_estimate": r.year_estimate,
        "body_style": r.body_style, "classification": r.classification,
        "speed_kmh": r.speed_kmh, "has_trailer": r.has_trailer,
        "dwell_seconds": r.dwell_seconds,
        "entered_at": _utc(r.entered_at), "exited_at": _utc(r.exited_at),
    }


@router.get("/vehicle-passes")
def vehicle_passes(
    since: str | None = None,
    camera_id: int | None = None,
    plate: str | None = None,
    pass_type: str | None = Query(None, description="entry | exit | parking | pass"),
    limit: int = Query(100, le=1000),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> dict:
    """Gate-pass log — one record per vehicle that passed, with plate/colour/type,
    entry/exit time, dwell, camera + role + direction. Filter ``pass_type=entry``
    for authoritative gate events (what NaturePaaS turns into tickets); parking
    roles produce advisory ``parking`` records. Poll with ?since=cursor."""
    q = db.query(VehiclePass)
    start = parse_dt(since)
    if start is not None:
        q = q.filter(VehiclePass.exited_at >= start)
    if camera_id is not None:
        q = q.filter(VehiclePass.camera_id == camera_id)
    if plate:
        q = q.filter(VehiclePass.plate_text.ilike(f"%{plate}%"))
    if pass_type:
        q = q.filter(VehiclePass.pass_type == pass_type)
    rows = q.order_by(VehiclePass.exited_at.asc()).limit(limit).all()
    passes = [_pass_dict(r) for r in rows]
    return {"count": len(passes), "cursor": passes[-1]["exited_at"] if passes else since,
            "passes": passes}


@router.get("/vehicle-lookup")
def vehicle_lookup(
    plate: str,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> dict:
    """Look up a plate's authoritative gate history — used at exit to verify the
    vehicle actually entered (so only detected vehicles exit) and to match the
    cashier's ticket. Returns entry/exit passes for the plate."""
    rows = (db.query(VehiclePass)
            .filter(VehiclePass.plate_text.ilike(plate))
            .order_by(VehiclePass.exited_at.asc()).all())
    entries = [_pass_dict(r) for r in rows if r.pass_type == "entry"]
    exits = [_pass_dict(r) for r in rows if r.pass_type == "exit"]
    return {
        "plate": plate,
        "has_entered": bool(entries),
        "has_exited": bool(exits),
        "last_entry": entries[-1] if entries else None,
        "last_exit": exits[-1] if exits else None,
        "entries": entries,
        "exits": exits,
    }


@router.get("/events")
def events(
    since: str | None = None,
    camera_id: int | None = None,
    event_type: str | None = None,
    limit: int = Query(200, le=1000),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> dict:
    """Incremental event stream. Pass the returned ``cursor`` back as ``since``."""
    q = db.query(Event)
    start = parse_dt(since)
    if start is not None:
        q = q.filter(Event.occurred_at > start)
    if camera_id is not None:
        q = q.filter(Event.camera_id == camera_id)
    if event_type:
        q = q.filter(Event.event_type == event_type)
    rows = q.order_by(Event.occurred_at.asc(), Event.id.asc()).limit(limit).all()
    items = [{
        "id": r.id, "camera_id": r.camera_id, "event_type": r.event_type,
        "severity": r.severity.value, "summary": r.summary,
        "payload": r.payload, "occurred_at": _utc(r.occurred_at),
    } for r in rows]
    return {"count": len(items), "cursor": items[-1]["occurred_at"] if items else since,
            "events": items}
