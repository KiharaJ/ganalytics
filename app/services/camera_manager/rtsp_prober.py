"""Probe an RTSP URL with OpenCV to read resolution / FPS / codec.

Works fully on CPU. If OpenCV/FFmpeg cannot open a stream the probe returns
``None`` rather than raising, so callers can try the next candidate URL.
"""
from __future__ import annotations

import logging
from urllib.parse import quote

from app.config import settings
from app.services.camera_manager.types import StreamInfo

logger = logging.getLogger(__name__)

# Common vendor RTSP path templates tried when the user gives no explicit path.
COMMON_RTSP_PATHS: tuple[str, ...] = (
    "/Streaming/Channels/101",   # Hikvision
    "/cam/realmonitor?channel=1&subtype=0",  # Dahua
    "/h264Preview_01_main",      # Reolink
    "/live/ch00_0",
    "/live/main",
    "/video1",
    "/stream1",
    "/onvif1",
    "/11",
    "/",
)


def opencv_available() -> bool:
    """True if the OpenCV backend can be imported (required to read frames)."""
    try:
        import cv2  # noqa: F401
        return True
    except ImportError:
        return False


def build_rtsp_url(
    ip: str,
    port: int,
    path: str,
    username: str | None = None,
    password: str | None = None,
) -> str:
    auth = ""
    if username:
        auth = quote(username, safe="")
        if password:
            auth += f":{quote(password, safe='')}"
        auth += "@"
    if not path.startswith("/"):
        path = "/" + path
    return f"rtsp://{auth}{ip}:{port}{path}"


def _fourcc_to_codec(fourcc_val: float) -> str | None:
    try:
        v = int(fourcc_val)
        if v <= 0:
            return None
        return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ") or None
    except Exception:  # pragma: no cover
        return None


def probe_rtsp(url: str, timeout_s: int | None = None) -> StreamInfo | None:
    """Open ``url`` and read one frame + stream metadata. Returns None on failure."""
    try:
        import cv2  # imported lazily so the app starts without OpenCV present
    except ImportError:  # pragma: no cover
        logger.warning("OpenCV not installed; cannot probe RTSP streams.")
        return None

    timeout_ms = (timeout_s or settings.probe_timeout_seconds) * 1000
    cap = None
    try:
        # FFMPEG backend honours these open/read timeout options (microseconds).
        import os

        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            f"rtsp_transport;tcp|stimeout;{timeout_ms * 1000}",
        )
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            return None
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        h, w = frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS) or None
        codec = _fourcc_to_codec(cap.get(cv2.CAP_PROP_FOURCC))
        return StreamInfo(
            rtsp_url=url,
            width=int(w),
            height=int(h),
            fps=round(float(fps), 2) if fps else None,
            codec=codec,
        )
    except Exception as exc:  # pragma: no cover - hardware/network dependent
        logger.debug("RTSP probe failed for %s: %s", url, exc)
        return None
    finally:
        if cap is not None:
            cap.release()
