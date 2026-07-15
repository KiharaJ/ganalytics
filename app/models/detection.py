"""Detection, tracking and recognition tables.

These are defined in Phase 1 so the schema is complete and migrations are
stable; the AI pipeline (Phase 2/3) writes to them. They intentionally use
generic columns plus a JSON ``attributes`` field so new detector outputs do
not require schema changes.
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, JSON, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin


class Detection(Base):
    """A single object detected in a single frame (the atomic unit)."""

    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(primary_key=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id"), index=True)
    track_id: Mapped[str | None] = mapped_column(String(64), index=True)
    object_type: Mapped[str] = mapped_column(String(64), index=True)  # vehicle/human/animal/object/...
    label: Mapped[str | None] = mapped_column(String(120))            # open-world class name
    confidence: Mapped[float] = mapped_column(Float, default=0.0)

    # Bounding box (pixels)
    bbox_x: Mapped[float | None] = mapped_column(Float)
    bbox_y: Mapped[float | None] = mapped_column(Float)
    bbox_w: Mapped[float | None] = mapped_column(Float)
    bbox_h: Mapped[float | None] = mapped_column(Float)

    frame_ts: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    attributes: Mapped[dict | None] = mapped_column(JSON)  # detector-specific extras


class Vehicle(Base, TimestampMixin):
    """A vehicle identity aggregated across detections/tracks."""

    __tablename__ = "vehicles"

    id: Mapped[int] = mapped_column(primary_key=True)
    track_id: Mapped[str | None] = mapped_column(String(64), index=True)
    vehicle_type: Mapped[str | None] = mapped_column(String(64))   # SUV, truck, bus...
    make: Mapped[str | None] = mapped_column(String(64))
    model: Mapped[str | None] = mapped_column(String(64))
    year_estimate: Mapped[int | None] = mapped_column(Integer)
    color: Mapped[str | None] = mapped_column(String(32))
    color_confidence: Mapped[float | None] = mapped_column(Float)
    axles: Mapped[int | None] = mapped_column(Integer)
    has_trailer: Mapped[bool | None] = mapped_column()
    classification: Mapped[str | None] = mapped_column(String(64))  # taxi/govt/tour/...
    attributes: Mapped[dict | None] = mapped_column(JSON)


class VehiclePass(Base):
    """A vehicle traversing a camera's field of view — the canonical, self-
    contained 'gate pass' record consumed by external systems (e.g. NaturePaaS
    ticketing). Denormalised so a single row has everything a consumer needs."""

    __tablename__ = "vehicle_passes"

    id: Mapped[int] = mapped_column(primary_key=True)
    vehicle_id: Mapped[int | None] = mapped_column(ForeignKey("vehicles.id"), index=True)
    camera_id: Mapped[int | None] = mapped_column(ForeignKey("cameras.id"), index=True)
    camera_name: Mapped[str | None] = mapped_column(String(120))
    location: Mapped[str | None] = mapped_column(String(255))
    camera_role: Mapped[str | None] = mapped_column(String(32))
    # entry | exit | parking | pass — authoritative gate events vs advisory.
    pass_type: Mapped[str | None] = mapped_column(String(32), index=True)
    direction: Mapped[str | None] = mapped_column(String(32))   # Entering/Exiting/…
    # Denormalised vehicle identity (also queryable for tickets).
    plate_text: Mapped[str | None] = mapped_column(String(32), index=True)
    plate_country: Mapped[str | None] = mapped_column(String(64))
    color: Mapped[str | None] = mapped_column(String(32))
    vehicle_type: Mapped[str | None] = mapped_column(String(64))
    # Fine-grained identity (Phase B), denormalised onto the pass for consumers.
    make: Mapped[str | None] = mapped_column(String(64))
    model: Mapped[str | None] = mapped_column(String(64))
    year_estimate: Mapped[int | None] = mapped_column(Integer)
    body_style: Mapped[str | None] = mapped_column(String(32))
    classification: Mapped[str | None] = mapped_column(String(64))  # Government/Bus/…
    speed_kmh: Mapped[float | None] = mapped_column(Float)
    occupants: Mapped[int | None] = mapped_column(Integer)
    has_trailer: Mapped[bool | None] = mapped_column()
    dwell_seconds: Mapped[float | None] = mapped_column(Float)
    entered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    exited_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    plate_id: Mapped[int | None] = mapped_column(ForeignKey("license_plates.id"))


class LicensePlate(Base, TimestampMixin):
    __tablename__ = "license_plates"

    id: Mapped[int] = mapped_column(primary_key=True)
    vehicle_id: Mapped[int | None] = mapped_column(ForeignKey("vehicles.id"), index=True)
    plate_text: Mapped[str | None] = mapped_column(String(32), index=True)
    country: Mapped[str | None] = mapped_column(String(64))
    plate_type: Mapped[str | None] = mapped_column(String(64))   # diplomatic/military/...
    ocr_confidence: Mapped[float | None] = mapped_column(Float)
    snapshot_id: Mapped[int | None] = mapped_column(ForeignKey("snapshots.id"))


class Animal(Base, TimestampMixin):
    __tablename__ = "animals"

    id: Mapped[int] = mapped_column(primary_key=True)
    track_id: Mapped[str | None] = mapped_column(String(64), index=True)
    species: Mapped[str | None] = mapped_column(String(64), index=True)
    herd_size: Mapped[int | None] = mapped_column(Integer)
    confidence: Mapped[float | None] = mapped_column(Float)
    attributes: Mapped[dict | None] = mapped_column(JSON)


class Human(Base, TimestampMixin):
    __tablename__ = "humans"

    id: Mapped[int] = mapped_column(primary_key=True)
    track_id: Mapped[str | None] = mapped_column(String(64), index=True)
    # Estimates only — never asserted identity (privacy by design).
    age_band_estimate: Mapped[str | None] = mapped_column(String(32))
    activity: Mapped[str | None] = mapped_column(String(64))   # walking/running/queue...
    has_safety_gear: Mapped[bool | None] = mapped_column()
    confidence: Mapped[float | None] = mapped_column(Float)
    attributes: Mapped[dict | None] = mapped_column(JSON)


class DetectedObject(Base, TimestampMixin):
    """Generic non-vehicle/human/animal objects (luggage, cones, fire, ...)."""

    __tablename__ = "objects"

    id: Mapped[int] = mapped_column(primary_key=True)
    track_id: Mapped[str | None] = mapped_column(String(64), index=True)
    object_class: Mapped[str | None] = mapped_column(String(64), index=True)
    confidence: Mapped[float | None] = mapped_column(Float)
    attributes: Mapped[dict | None] = mapped_column(JSON)
