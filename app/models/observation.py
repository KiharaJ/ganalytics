"""Generic per-camera observation — the module-agnostic metric store.

Vehicle passes have their own typed table (the NaturePaaS contract). Every OTHER
scene module — livestock headcount, salon chair occupancy, carwash throughput — is
open-ended, so instead of a bespoke table per vertical each writes its domain
metrics here: one row is one ``(metric, label, value)`` sample at a point in time,
with a JSON ``payload`` for the full breakdown. Analytics then query one place
across every module.
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin


class Observation(Base, TimestampMixin):
    __tablename__ = "observations"

    id: Mapped[int] = mapped_column(primary_key=True)
    camera_id: Mapped[int | None] = mapped_column(
        ForeignKey("cameras.id"), index=True
    )
    scene_type: Mapped[str] = mapped_column(String(32), index=True)   # livestock, salon, …
    metric: Mapped[str] = mapped_column(String(64), index=True)       # headcount, occupancy, …
    label: Mapped[str | None] = mapped_column(String(64))             # cow, sheep, chair_2, …
    value: Mapped[float] = mapped_column(Float, default=0.0)
    observed_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    payload: Mapped[dict | None] = mapped_column(JSON)

    __table_args__ = (
        Index("ix_observations_scene_metric_time", "scene_type", "metric", "observed_at"),
    )
