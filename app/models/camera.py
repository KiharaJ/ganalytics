"""Camera and per-camera stream models."""
from __future__ import annotations

import enum
from datetime import datetime

from sqlalchemy import (
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin


class CameraStatus(str, enum.Enum):
    UNCONFIGURED = "unconfigured"
    ONLINE = "online"
    OFFLINE = "offline"
    UNREACHABLE = "unreachable"
    AUTH_FAILED = "auth_failed"
    ERROR = "error"


class CameraRole(str, enum.Enum):
    """Where the camera sits in the gate workflow — drives how its detections
    are treated downstream (authoritative gate event vs advisory observation)."""

    ENTRY_GATE = "entry_gate"        # at the barrier; authoritative ENTRY + plate
    EXIT_GATE = "exit_gate"          # at the barrier; authoritative EXIT + plate
    PARKING_ENTRY = "parking_entry"  # holding area before entry; advisory only
    PARKING_EXIT = "parking_exit"    # holding area before exit; advisory only
    GENERIC = "generic"


class Camera(Base, TimestampMixin):
    """A physical/logical camera. Onboarding needs only the connection fields;
    the capability fields are filled in automatically by the probe service."""

    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)

    # ── Connection (user-provided) ──────────────────────────────────────────
    ip_address: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    port: Mapped[int] = mapped_column(Integer, default=554)
    username: Mapped[str | None] = mapped_column(String(120))
    # NOTE: stored for unattended reconnection; encrypt at rest in production.
    password: Mapped[str | None] = mapped_column(String(255))
    rtsp_path: Mapped[str | None] = mapped_column(String(255))
    onvif_port: Mapped[int | None] = mapped_column(Integer, default=80)

    # ── Scene module + stream source ────────────────────────────────────────
    # Which analytics module runs on this camera. "parking" (default) keeps the
    # original vehicle pipeline + NaturePaaS contract; other values (e.g.
    # "livestock") select a different SceneModule. See app/services/ai/scenes/.
    scene_type: Mapped[str] = mapped_column(String(32), default="parking", nullable=False)
    # How the stream is reached: "rtsp" (an IP camera, the default), "hls" (a
    # direct .m3u8), or "web" (a page/YouTube URL resolved via yt-dlp). For non-rtsp
    # sources the playable URL is derived from ``stream_url``.
    source_type: Mapped[str] = mapped_column(String(16), default="rtsp", nullable=False)
    stream_url: Mapped[str | None] = mapped_column(String(1024))

    # ── Placement (user-provided) ───────────────────────────────────────────
    location: Mapped[str | None] = mapped_column(String(255))
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    direction: Mapped[str | None] = mapped_column(String(64))   # e.g. "Entering"
    lane: Mapped[str | None] = mapped_column(String(64))
    role: Mapped[str] = mapped_column(String(32), default=CameraRole.GENERIC.value)
    barrier_controlled: Mapped[bool] = mapped_column(default=False)

    # ── Motion calibration (Phase A vehicle intelligence) ───────────────────
    # On-screen direction a vehicle moves when ENTERING (up/down/left/right);
    # lets a pass be labelled Entering/Exiting from its net displacement.
    inbound_motion: Mapped[str | None] = mapped_column(String(8))
    # Ground-plane scale (metres per pixel) used to turn pixel speed into km/h.
    # Null = uncalibrated; speed is then reported as unknown rather than guessed.
    meters_per_pixel: Mapped[float | None] = mapped_column(Float)

    # ── Auto-detected capabilities ──────────────────────────────────────────
    status: Mapped[CameraStatus] = mapped_column(
        Enum(CameraStatus), default=CameraStatus.UNCONFIGURED, nullable=False
    )
    resolved_rtsp_url: Mapped[str | None] = mapped_column(String(512))
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    fps: Mapped[float | None] = mapped_column(Float)
    codec: Mapped[str | None] = mapped_column(String(32))
    onvif_supported: Mapped[bool | None] = mapped_column()
    ptz_supported: Mapped[bool | None] = mapped_column()
    night_vision: Mapped[bool | None] = mapped_column()
    manufacturer: Mapped[str | None] = mapped_column(String(120))
    model: Mapped[str | None] = mapped_column(String(120))

    last_probed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_error: Mapped[str | None] = mapped_column(Text)

    streams: Mapped[list["CameraStream"]] = relationship(
        back_populates="camera", cascade="all, delete-orphan"
    )

    @property
    def has_credentials(self) -> bool:
        return bool(self.username)


class CameraStream(Base, TimestampMixin):
    """A discovered media profile / stream URL for a camera (ONVIF profiles)."""

    __tablename__ = "camera_streams"

    id: Mapped[int] = mapped_column(primary_key=True)
    camera_id: Mapped[int] = mapped_column(
        ForeignKey("cameras.id", ondelete="CASCADE"), index=True
    )
    profile_name: Mapped[str | None] = mapped_column(String(120))
    rtsp_url: Mapped[str] = mapped_column(String(512), nullable=False)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    fps: Mapped[float | None] = mapped_column(Float)
    codec: Mapped[str | None] = mapped_column(String(32))
    is_primary: Mapped[bool] = mapped_column(default=False)

    camera: Mapped["Camera"] = relationship(back_populates="streams")
