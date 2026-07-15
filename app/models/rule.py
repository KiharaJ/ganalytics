"""User-defined alert rules (Phase 5)."""
from __future__ import annotations

from sqlalchemy import Boolean, Enum, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin
from app.models.event import Severity


class Rule(Base, TimestampMixin):
    """A condition that raises an alert. A rule matches a *presence* when its
    type/label filters pass; it then fires on one of:
      * dwell   — the presence has been around >= min_dwell_seconds,
      * count   — >= min_count matching presences are active at once,
      * appear  — (neither set) the matching presence first appears.
    """

    __tablename__ = "rules"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    # Match filters (all optional; None/empty = any).
    object_type: Mapped[str | None] = mapped_column(String(32))   # vehicle/human/animal/object
    label_contains: Mapped[str | None] = mapped_column(String(120))

    # Trigger conditions.
    min_dwell_seconds: Mapped[int] = mapped_column(Integer, default=0)
    min_count: Mapped[int] = mapped_column(Integer, default=0)

    severity: Mapped[Severity] = mapped_column(Enum(Severity), default=Severity.WARNING)
    cooldown_seconds: Mapped[int] = mapped_column(Integer, default=60)

    # Notification (best-effort; alert is always recorded in the DB).
    notify: Mapped[str] = mapped_column(String(16), default="none")  # none | webhook
    webhook_url: Mapped[str | None] = mapped_column(String(512))
