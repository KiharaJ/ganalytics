"""Face detection (OpenCV YuNet) with a tiny IoU tracker for stable IDs → dwell.

YuNet is a ~240 KB ONNX face detector bundled in weights/. We assign each face a
persistent synthetic track id by IoU-matching against the previous frame, so faces
accrue dwell and render like any other detection.
"""
from __future__ import annotations

import logging
from pathlib import Path

from app.config import PROJECT_ROOT
from app.services.ai.detector.base import TrackedObject

logger = logging.getLogger(__name__)
_MODEL = PROJECT_ROOT / "weights" / "face_detection_yunet_2023mar.onnx"


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, x2 - x1), max(0, y2 - y1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def face_detection_available() -> bool:
    return _MODEL.exists()


class FaceDetector:
    def __init__(self, min_conf: float = 0.6, iou_match: float = 0.3) -> None:
        self._yn = None
        self._min = min_conf
        self._iou = iou_match
        self._size = None
        self._tracks: dict[int, tuple] = {}
        self._next = 1

    def _lazy(self, w: int, h: int) -> None:
        import cv2
        if self._yn is None:
            self._yn = cv2.FaceDetectorYN.create(str(_MODEL), "", (w, h), self._min)
            self._size = (w, h)
        elif self._size != (w, h):
            self._yn.setInputSize((w, h))
            self._size = (w, h)

    def _assign(self, box) -> int:
        best, match = self._iou, None
        for fid, prev in self._tracks.items():
            i = _iou(box, prev)
            if i >= best:
                best, match = i, fid
        if match is not None:
            return match
        fid = self._next
        self._next += 1
        return fid

    def detect(self, frame) -> list[TrackedObject]:
        try:
            h, w = frame.shape[:2]
            self._lazy(w, h)
            _n, faces = self._yn.detect(frame)
            out: list[TrackedObject] = []
            current: dict[int, tuple] = {}
            if faces is not None:
                for f in faces:
                    x, y, bw, bh = (int(v) for v in f[:4])
                    if bw <= 0 or bh <= 0:
                        continue
                    conf = float(f[-1])
                    fid = self._assign((x, y, bw, bh))
                    current[fid] = (x, y, bw, bh)
                    out.append(TrackedObject(
                        label="face", object_type="face", confidence=conf,
                        bbox=(x, y, bw, bh), track_id=f"face{fid}",
                    ))
            self._tracks = current
            return out
        except Exception:  # pragma: no cover - never break the pipeline over faces
            logger.exception("Face detection failed")
            return []
