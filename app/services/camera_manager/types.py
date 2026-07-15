"""Shared dataclasses for the camera manager."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StreamInfo:
    rtsp_url: str
    profile_name: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    codec: str | None = None


@dataclass
class ProbeResult:
    """Outcome of probing a camera. ``status`` mirrors CameraStatus values."""

    reachable: bool = False
    authenticated: bool = False
    status: str = "unreachable"
    resolved_rtsp_url: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    codec: str | None = None
    onvif_supported: bool | None = None
    ptz_supported: bool | None = None
    night_vision: bool | None = None
    manufacturer: str | None = None
    model: str | None = None
    streams: list[StreamInfo] = field(default_factory=list)
    error: str | None = None
    notes: list[str] = field(default_factory=list)
