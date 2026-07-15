"""Lightweight stream-health check used by the monitor loop and API."""
from __future__ import annotations

from dataclasses import dataclass

from app.services.camera_manager.rtsp_prober import probe_rtsp


@dataclass
class HealthStatus:
    online: bool
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    detail: str | None = None


def check_stream_health(rtsp_url: str, timeout_s: int = 8) -> HealthStatus:
    """Attempt to read one frame from an already-resolved RTSP URL."""
    info = probe_rtsp(rtsp_url, timeout_s)
    if info is None:
        return HealthStatus(online=False, detail="No frame received")
    return HealthStatus(
        online=True,
        width=info.width,
        height=info.height,
        fps=info.fps,
        detail="OK",
    )
