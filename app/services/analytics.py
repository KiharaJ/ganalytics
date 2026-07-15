"""Phase 4 analytics: aggregation, trends, heatmaps and historical search.

Built entirely on the rows the AI pipeline already writes (detections, events,
vehicles, animals, humans). Counts and bucketing use SQL ``GROUP BY`` so they
scale; the few dialect-specific bits (hour/day bucketing) are isolated in the
helpers below and support SQLite (dev) and PostgreSQL (prod).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models.camera import Camera
from app.models.detection import Animal, Detection, Human, LicensePlate, Vehicle
from app.models.event import Event


# ── time helpers ─────────────────────────────────────────────────────────────
def parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "")).replace(tzinfo=None)
    except ValueError:
        return None


def window(since: str | None, until: str | None) -> tuple[datetime, datetime]:
    """Resolve a [since, until] window, defaulting to the last 24h (UTC, naive)."""
    # Naive UTC to match SQLite's CURRENT_TIMESTAMP (utcnow() is deprecated in 3.13).
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    end = parse_dt(until) or now
    start = parse_dt(since) or (end - timedelta(hours=24))
    return start, end


def _dialect(db: Session) -> str:
    return db.get_bind().dialect.name


def _hour_expr(db: Session, col):
    d = _dialect(db)
    if d == "postgresql":
        return func.to_char(col, "HH24")
    if d == "mysql":
        return func.date_format(col, "%H")     # MySQL: strftime doesn't exist
    return func.strftime("%H", col)  # sqlite


def _bucket_expr(db: Session, col, interval: str):
    """String bucket key for a timestamp, by 'hour' or 'day'."""
    d = _dialect(db)
    if d == "postgresql":
        pattern = 'YYYY-MM-DD"T"HH24:00' if interval == "hour" else "YYYY-MM-DD"
        return func.to_char(func.date_trunc(interval, col), pattern)
    # strftime/DATE_FORMAT share these codes (%Y %m %d %H); literals (T, :, 00) pass through.
    pattern = "%Y-%m-%dT%H:00" if interval == "hour" else "%Y-%m-%d"
    if d == "mysql":
        return func.date_format(col, pattern)  # MySQL: strftime doesn't exist
    return func.strftime(pattern, col)  # sqlite


# ── summary ──────────────────────────────────────────────────────────────────
def summary(db: Session, camera_id: int | None, since: str | None, until: str | None) -> dict:
    start, end = window(since, until)

    det_q = db.query(Detection).filter(
        Detection.frame_ts >= start, Detection.frame_ts <= end
    )
    if camera_id is not None:
        det_q = det_q.filter(Detection.camera_id == camera_id)

    by_type = dict(
        det_q.with_entities(Detection.object_type, func.count())
        .group_by(Detection.object_type)
        .all()
    )
    total = sum(by_type.values())
    unique_tracks = det_q.with_entities(
        func.count(func.distinct(Detection.track_id))
    ).scalar() or 0

    # Events by type
    ev_q = db.query(Event.event_type, func.count()).filter(
        Event.occurred_at >= start, Event.occurred_at <= end
    )
    if camera_id is not None:
        ev_q = ev_q.filter(Event.camera_id == camera_id)
    events_by_type = dict(ev_q.group_by(Event.event_type).all())

    # Vehicle colour / animal species breakdowns (recognition tables)
    colors = dict(
        db.query(Vehicle.color, func.count())
        .filter(Vehicle.created_at >= start, Vehicle.created_at <= end, Vehicle.color.isnot(None))
        .group_by(Vehicle.color)
        .all()
    )
    species = dict(
        db.query(Animal.species, func.count())
        .filter(Animal.created_at >= start, Animal.created_at <= end, Animal.species.isnot(None))
        .group_by(Animal.species)
        .all()
    )

    # Vehicle make / make+model breakdowns (Phase B classification)
    makes = dict(
        db.query(Vehicle.make, func.count())
        .filter(Vehicle.created_at >= start, Vehicle.created_at <= end, Vehicle.make.isnot(None))
        .group_by(Vehicle.make)
        .all()
    )
    mm_rows = (
        db.query(Vehicle.make, Vehicle.model, func.count().label("c"))
        .filter(Vehicle.created_at >= start, Vehicle.created_at <= end, Vehicle.make.isnot(None))
        .group_by(Vehicle.make, Vehicle.model)
        .order_by(func.count().desc())
        .limit(10)
        .all()
    )
    models = {" ".join(x for x in (mk, md) if x): c for mk, md, c in mm_rows}
    classes = dict(
        db.query(Vehicle.classification, func.count())
        .filter(Vehicle.created_at >= start, Vehicle.created_at <= end,
                Vehicle.classification.isnot(None))
        .group_by(Vehicle.classification)
        .all()
    )

    # Peak hour (by detection volume)
    hour = _hour_expr(db, Detection.frame_ts)
    hour_rows = (
        det_q.with_entities(hour.label("h"), func.count().label("c"))
        .group_by("h")
        .all()
    )
    peak = max(hour_rows, key=lambda r: r.c, default=None)
    peak_hour = {"hour": peak.h, "count": peak.c} if peak else None

    return {
        "window": {"since": start.isoformat(), "until": end.isoformat()},
        "camera_id": camera_id,
        "total_detections": total,
        "unique_tracks": unique_tracks,
        "by_object_type": by_type,
        "events_by_type": events_by_type,
        "vehicle_colors": colors,
        "vehicle_makes": makes,
        "vehicle_models": models,
        "vehicle_classes": classes,
        "animal_species": species,
        "peak_hour": peak_hour,
        "traffic": _traffic(db, camera_id, start, end),
    }


def _traffic(db: Session, camera_id: int | None, start: datetime, end: datetime) -> dict:
    """Entering/leaving vehicle counts, derived from each camera's configured
    direction. Counts distinct vehicle tracks per camera."""
    q = (
        db.query(Detection.camera_id, func.count(func.distinct(Detection.track_id)))
        .filter(
            Detection.object_type == "vehicle",
            Detection.frame_ts >= start,
            Detection.frame_ts <= end,
        )
    )
    if camera_id is not None:
        q = q.filter(Detection.camera_id == camera_id)
    per_cam = q.group_by(Detection.camera_id).all()

    directions = {c.id: (c.direction or "").lower() for c in db.query(Camera).all()}
    entering = leaving = unknown = 0
    for cam_id, cnt in per_cam:
        d = directions.get(cam_id, "")
        if "enter" in d:
            entering += cnt
        elif "exit" in d or "leav" in d:
            leaving += cnt
        else:
            unknown += cnt
    return {"entering": entering, "leaving": leaving, "undirected": unknown}


# ── time series ──────────────────────────────────────────────────────────────
_METRIC_SOURCES = {
    "detections": (Detection, Detection.frame_ts),
    "vehicles": (Vehicle, Vehicle.created_at),
    "animals": (Animal, Animal.created_at),
    "humans": (Human, Human.created_at),
    "events": (Event, Event.occurred_at),
}


def timeseries(
    db: Session,
    metric: str,
    interval: str,
    camera_id: int | None,
    since: str | None,
    until: str | None,
) -> dict:
    if metric not in _METRIC_SOURCES:
        raise ValueError(f"Unknown metric '{metric}'")
    if interval not in ("hour", "day"):
        raise ValueError("interval must be 'hour' or 'day'")

    model, time_col = _METRIC_SOURCES[metric]
    start, end = window(since, until)
    bucket = _bucket_expr(db, time_col, interval)

    q = db.query(bucket.label("b"), func.count().label("c")).filter(
        time_col >= start, time_col <= end
    )
    # Only detections/events carry camera_id.
    if camera_id is not None and hasattr(model, "camera_id"):
        q = q.filter(model.camera_id == camera_id)

    rows = q.group_by("b").order_by("b").all()
    return {
        "metric": metric,
        "interval": interval,
        "window": {"since": start.isoformat(), "until": end.isoformat()},
        "points": [{"bucket": r.b, "count": r.c} for r in rows],
    }


# ── heatmap ──────────────────────────────────────────────────────────────────
def heatmap(
    db: Session,
    camera_id: int,
    since: str | None,
    until: str | None,
    grid: int = 16,
    object_type: str | None = None,
) -> dict:
    grid = max(2, min(64, grid))
    start, end = window(since, until)
    cam = db.get(Camera, camera_id)
    w = (cam.width if cam else None) or 1920
    h = (cam.height if cam else None) or 1080

    q = db.query(Detection.bbox_x, Detection.bbox_y, Detection.bbox_w, Detection.bbox_h).filter(
        Detection.camera_id == camera_id,
        Detection.frame_ts >= start,
        Detection.frame_ts <= end,
        Detection.bbox_x.isnot(None),
    )
    if object_type:
        q = q.filter(Detection.object_type == object_type)

    cells = [[0] * grid for _ in range(grid)]
    peak = 0
    for bx, by, bw, bh in q.all():
        cx = bx + (bw or 0) / 2
        cy = by + (bh or 0) / 2
        gx = min(grid - 1, max(0, int(cx / w * grid)))
        gy = min(grid - 1, max(0, int(cy / h * grid)))
        cells[gy][gx] += 1
        peak = max(peak, cells[gy][gx])

    return {
        "camera_id": camera_id,
        "grid": grid,
        "frame_width": w,
        "frame_height": h,
        "max": peak,
        "cells": cells,
        "window": {"since": start.isoformat(), "until": end.isoformat()},
    }


# ── historical search ────────────────────────────────────────────────────────
def search(
    db: Session,
    *,
    q: str | None = None,
    object_type: str | None = None,
    color: str | None = None,
    plate: str | None = None,
    species: str | None = None,
    make: str | None = None,
    model: str | None = None,
    classification: str | None = None,
    camera_id: int | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int = 100,
) -> dict:
    start, end = window(since, until)
    limit = max(1, min(limit, 500))
    result: dict[str, Any] = {"window": {"since": start.isoformat(), "until": end.isoformat()}}

    det_q = db.query(Detection).filter(
        Detection.frame_ts >= start, Detection.frame_ts <= end
    )
    if camera_id is not None:
        det_q = det_q.filter(Detection.camera_id == camera_id)
    if object_type:
        det_q = det_q.filter(Detection.object_type == object_type)
    if q:
        det_q = det_q.filter(Detection.label.ilike(f"%{q}%"))
    result["detections"] = [
        {
            "id": d.id, "camera_id": d.camera_id, "track_id": d.track_id,
            "object_type": d.object_type, "label": d.label, "confidence": d.confidence,
            "frame_ts": d.frame_ts.isoformat() if d.frame_ts else None,
            "attributes": d.attributes,
        }
        for d in det_q.order_by(Detection.id.desc()).limit(limit).all()
    ]

    if color or make or model or classification:
        vq = db.query(Vehicle)
        if color:
            vq = vq.filter(Vehicle.color.ilike(f"%{color}%"))
        if make:
            vq = vq.filter(Vehicle.make.ilike(f"%{make}%"))
        if model:
            vq = vq.filter(Vehicle.model.ilike(f"%{model}%"))
        if classification:
            vq = vq.filter(Vehicle.classification.ilike(f"%{classification}%"))
        veh = vq.order_by(Vehicle.id.desc()).limit(limit).all()
        result["vehicles"] = [
            {"id": v.id, "track_id": v.track_id, "vehicle_type": v.vehicle_type,
             "color": v.color, "make": v.make, "model": v.model,
             "year_estimate": v.year_estimate,
             "body_style": (v.attributes or {}).get("body_style"),
             "classification": v.classification,
             "created_at": v.created_at.isoformat()}
            for v in veh
        ]

    if plate:
        plates = (
            db.query(LicensePlate)
            .filter(LicensePlate.plate_text.ilike(f"%{plate}%"))
            .order_by(LicensePlate.id.desc()).limit(limit).all()
        )
        result["plates"] = [
            {"id": p.id, "vehicle_id": p.vehicle_id, "plate_text": p.plate_text,
             "country": p.country, "ocr_confidence": p.ocr_confidence}
            for p in plates
        ]

    if species:
        animals = (
            db.query(Animal)
            .filter(Animal.species.ilike(f"%{species}%"))
            .order_by(Animal.id.desc()).limit(limit).all()
        )
        result["animals"] = [
            {"id": a.id, "track_id": a.track_id, "species": a.species,
             "confidence": a.confidence, "created_at": a.created_at.isoformat()}
            for a in animals
        ]

    return result
