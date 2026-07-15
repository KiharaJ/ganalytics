"""Ultralytics YOLO detector + ByteTrack tracking backend."""
from __future__ import annotations

import logging
from typing import Any

from app.services.ai.detector.base import Detector, TrackedObject
from app.services.ai.taxonomy import classify

logger = logging.getLogger(__name__)


class UltralyticsYOLODetector(Detector):
    """Wraps an Ultralytics model. Each instance owns its own tracker state,
    so one detector per camera keeps track IDs from leaking across streams."""

    def __init__(
        self,
        model_name: str,
        confidence: float = 0.35,
        device: str = "cpu",
        tracker: str = "bytetrack.yaml",
        imgsz: int = 640,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - exercised via factory
            raise RuntimeError(
                "Ultralytics is not installed. Install the AI pipeline deps with: "
                "pip install ultralytics torch torchvision"
            ) from exc

        self._model_name = model_name
        self._conf = confidence
        self._device = device
        self._tracker = tracker
        self._imgsz = imgsz
        # Loads weights (auto-downloads on first use, e.g. yolo11n.pt ~5 MB).
        self._model = YOLO(model_name)
        logger.info("Loaded YOLO model '%s' on device '%s'", model_name, device)

    @property
    def model_name(self) -> str:
        return self._model_name

    def track(self, frame: Any) -> list[TrackedObject]:
        results = self._model.track(
            frame,
            persist=True,
            tracker=self._tracker,
            conf=self._conf,
            imgsz=self._imgsz,
            device=self._device,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        boxes = getattr(res, "boxes", None)
        n = 0 if boxes is None else len(boxes)
        if n == 0:
            return []

        names = res.names  # {class_id: label}
        out: list[TrackedObject] = []
        ids = boxes.id
        xywh = boxes.xywh  # center-x, center-y, w, h
        cls = boxes.cls
        conf = boxes.conf

        for i in range(n):
            label = names.get(int(cls[i].item()), "object")
            cx, cy, w, h = (float(v) for v in xywh[i].tolist())
            track_id = str(int(ids[i].item())) if ids is not None else None
            out.append(
                TrackedObject(
                    label=label,
                    object_type=classify(label),
                    confidence=round(float(conf[i].item()), 4),
                    bbox=(cx - w / 2, cy - h / 2, w, h),  # -> top-left x,y,w,h
                    track_id=track_id,
                )
            )
        return out


class YoloWorldDetector(UltralyticsYOLODetector):
    """Open-vocabulary detector (YOLO-World): detects arbitrary classes given by
    name, so objects without a COCO label (e.g. a kick-scooter) can be found."""

    def __init__(
        self,
        model_name: str,
        classes: list[str],
        confidence: float = 0.3,
        device: str = "cpu",
        tracker: str = "bytetrack.yaml",
        imgsz: int = 640,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Ultralytics is not installed.") from exc

        self._model_name = model_name
        self._conf = confidence
        self._device = device
        self._tracker = tracker
        self._imgsz = imgsz
        self._model = YOLO(model_name)
        self._model.set_classes(classes)  # downloads CLIP text model on first use
        logger.info("Loaded YOLO-World '%s' with classes=%s", model_name, classes)
