"""Orchestrates zero-touch onboarding for a single camera.

Strategy:
  1. Quick TCP reachability check on the RTSP (and ONVIF) port.
  2. Interrogate ONVIF (if reachable) for device info + advertised stream URIs.
  3. Build an ordered list of candidate RTSP URLs:
        explicit user path  ->  ONVIF-advertised URIs  ->  vendor templates
  4. Probe each candidate with OpenCV until one yields a frame.
  5. Summarise everything into a ProbeResult the API persists onto the Camera.
"""
from __future__ import annotations

import logging
import socket

from app.config import settings
from app.services.camera_manager.onvif_discovery import query_onvif
from app.services.camera_manager.rtsp_prober import (
    COMMON_RTSP_PATHS,
    build_rtsp_url,
    opencv_available,
    probe_rtsp,
)
from app.services.camera_manager.types import ProbeResult, StreamInfo

logger = logging.getLogger(__name__)


def _tcp_open(host: str, port: int, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _inject_credentials(uri: str, username: str | None, password: str | None) -> str:
    """Insert user:pass@ into an ONVIF-advertised rtsp URL if missing."""
    if not username or "://" not in uri or "@" in uri.split("://", 1)[1]:
        return uri
    scheme, rest = uri.split("://", 1)
    from urllib.parse import quote

    auth = quote(username, safe="")
    if password:
        auth += f":{quote(password, safe='')}"
    return f"{scheme}://{auth}@{rest}"


def probe_camera(
    ip: str,
    port: int = 554,
    username: str | None = None,
    password: str | None = None,
    rtsp_path: str | None = None,
    onvif_port: int | None = 80,
) -> ProbeResult:
    result = ProbeResult()

    # 1. Reachability
    if not _tcp_open(ip, port):
        result.status = "unreachable"
        result.error = f"TCP connect to {ip}:{port} failed"
        return result
    result.reachable = True

    # 1b. Fail loudly if we can't decode streams at all — otherwise every
    #     candidate silently fails and looks like an auth/path problem.
    if not opencv_available():
        result.status = "error"
        result.error = (
            "Camera is reachable but OpenCV is not installed, so AVAP cannot open "
            "the video stream. Install it with: "
            "pip install opencv-python-headless"
        )
        result.notes.append("OpenCV (cv2) missing — stream probing disabled")
        return result

    # 2. ONVIF interrogation (best-effort)
    onvif_uris: list[str] = []
    if onvif_port:
        onvif = query_onvif(ip, onvif_port, username, password)
        result.onvif_supported = onvif.supported
        if onvif.supported:
            result.manufacturer = onvif.manufacturer
            result.model = onvif.model
            result.ptz_supported = onvif.ptz_supported
            onvif_uris = onvif.stream_uris
            result.notes.append("ONVIF device responded")
        elif onvif.error:
            result.notes.append(f"ONVIF: {onvif.error}")

    # 3. Build ordered candidate URL list (de-duplicated)
    candidates: list[str] = []
    seen: set[str] = set()

    def add(url: str) -> None:
        if url and url not in seen:
            seen.add(url)
            candidates.append(url)

    if rtsp_path:
        add(build_rtsp_url(ip, port, rtsp_path, username, password))
    for uri in onvif_uris:
        add(_inject_credentials(uri, username, password))
    for path in COMMON_RTSP_PATHS:
        add(build_rtsp_url(ip, port, path, username, password))

    # 4. Probe candidates
    for url in candidates:
        info: StreamInfo | None = probe_rtsp(url, settings.probe_timeout_seconds)
        if info is not None:
            result.streams.append(info)
            result.resolved_rtsp_url = info.rtsp_url
            result.width = info.width
            result.height = info.height
            result.fps = info.fps
            result.codec = info.codec
            result.authenticated = True
            result.status = "online"
            result.notes.append(f"Stream opened: {_redact(url)}")
            return result

    # 5. Reachable but no stream opened
    result.status = "auth_failed" if username else "error"
    result.error = (
        "Reachable but no RTSP stream could be opened. "
        "Check credentials, RTSP path, or codec support."
    )
    return result


def _redact(url: str) -> str:
    """Hide credentials when echoing a URL into notes/logs."""
    if "@" not in url or "://" not in url:
        return url
    scheme, rest = url.split("://", 1)
    return f"{scheme}://***@{rest.split('@', 1)[1]}"
