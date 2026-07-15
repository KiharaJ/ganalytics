"""Snapshot and short-clip capture from an RTSP stream (CPU-only, OpenCV).

Media bytes are written through the storage abstraction so the same code path
works for local disk today and object storage later.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from app.services.storage import get_storage

logger = logging.getLogger(__name__)


@dataclass
class SnapshotResult:
    storage_key: str
    width: int
    height: int


def capture_snapshot(rtsp_url: str, camera_id: int, ts_token: str) -> SnapshotResult | None:
    """Grab one JPEG frame. ``ts_token`` is a caller-supplied unique string
    (e.g. an ISO timestamp) used to build the storage key — keeps this function
    deterministic and free of wall-clock calls."""
    try:
        import cv2
    except ImportError:  # pragma: no cover
        logger.warning("OpenCV not installed; cannot capture snapshots.")
        return None

    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            return None
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            return None
        h, w = frame.shape[:2]
        key = f"snapshots/cam_{camera_id}/{ts_token}.jpg"
        get_storage().save(key, buf.tobytes())
        return SnapshotResult(storage_key=key, width=int(w), height=int(h))
    finally:
        cap.release()


def record_clip(
    rtsp_url: str,
    camera_id: int,
    ts_token: str,
    duration_s: int = 10,
    max_frames: int = 600,
) -> str | None:
    """Record a short MP4 clip to a temp file then store it. Returns storage key.

    Bounded by both ``duration_s`` and ``max_frames`` so a stalled/hi-FPS stream
    can never run unbounded.
    """
    try:
        import cv2
    except ImportError:  # pragma: no cover
        return None

    import tempfile
    from pathlib import Path

    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    writer = None
    tmp_path: Path | None = None
    try:
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if w == 0 or h == 0:
            ok, frame = cap.read()
            if not ok:
                return None
            h, w = frame.shape[:2]

        tmp_path = Path(tempfile.gettempdir()) / f"avap_{camera_id}_{ts_token}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (w, h))

        frame_budget = min(max_frames, int(fps * duration_s) + 1)
        written = 0
        while written < frame_budget:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            writer.write(frame)
            written += 1
        writer.release()
        writer = None

        key = f"clips/cam_{camera_id}/{ts_token}.mp4"
        get_storage().save(key, tmp_path.read_bytes())
        return key
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:  # pragma: no cover
                pass
