"""License-plate localization stage.

Finds candidate plate *regions* inside a vehicle crop so OCR runs on a tight,
upscaled plate image instead of the whole car (which is full of body panels and
scene text). Pluggable:

* ``ContourPlateDetector`` — classical OpenCV morphology + contour filtering.
  No model download; works on CPU out of the box.
* ``YoloPlateDetector`` — used automatically when ``AVAP_PLATE_MODEL`` points to
  a YOLO license-plate weights file. Drop in trained weights for best accuracy.
"""
from __future__ import annotations

import abc
import logging
from pathlib import Path
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)

BBox = tuple[int, int, int, int]  # x, y, w, h within the crop


class PlateDetector(abc.ABC):
    name = "plate_detector"

    @abc.abstractmethod
    def detect(self, crop: Any) -> list[BBox]:
        """Return candidate plate regions (best first), or [] if none."""


class ContourPlateDetector(PlateDetector):
    """Classical localizer: blackhat → gradient → close → threshold → contours,
    filtered to plate-like aspect ratios and sizes."""

    name = "contour"

    def detect(self, crop: Any) -> list[BBox]:
        try:
            import cv2
            import numpy as np
        except ImportError:  # pragma: no cover
            return []
        if crop is None or crop.size == 0:
            return []

        h, w = crop.shape[:2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        rect_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 8))

        # Reveal dark text on a lighter plate, then emphasise vertical edges.
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kern)
        grad = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
        grad = np.absolute(grad)
        gmin, gmax = float(grad.min()), float(grad.max())
        grad = (255 * ((grad - gmin) / (gmax - gmin + 1e-6))).astype("uint8")

        # Close gaps between characters into a single plate blob, then threshold.
        grad = cv2.morphologyEx(grad, cv2.MORPH_CLOSE, rect_kern)
        thresh = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        thresh = cv2.erode(thresh, None, iterations=2)
        thresh = cv2.dilate(thresh, None, iterations=2)

        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[tuple[int, BBox]] = []
        for c in cnts:
            x, y, cw, ch = cv2.boundingRect(c)
            if ch == 0 or cw < 40:
                continue
            ar = cw / float(ch)
            area_frac = (cw * ch) / float(w * h)
            # Plates are wide rectangles occupying a small slice of the vehicle.
            if 2.0 <= ar <= 6.5 and 0.004 <= area_frac <= 0.40:
                candidates.append((cw * ch, (x, y, cw, ch)))

        candidates.sort(key=lambda t: -t[0])  # largest plausible region first
        return [box for _area, box in candidates[:4]]


def open_image_models_available() -> bool:
    try:
        import open_image_models  # noqa: F401
        return True
    except ImportError:
        return False


class OpenImagePlateDetector(PlateDetector):
    """Purpose-built ONNX YOLO-v9 plate detector (open-image-models, CPU)."""

    name = "open-image-models"

    def __init__(self, model_name: str) -> None:
        from open_image_models import LicensePlateDetector

        self._det = LicensePlateDetector(detection_model=model_name)
        logger.info("Loaded open-image-models plate detector '%s'", model_name)

    def detect(self, crop: Any) -> list[BBox]:
        if crop is None or getattr(crop, "size", 0) == 0:
            return []
        try:
            results = self._det.predict(crop)
        except Exception:  # pragma: no cover
            logger.exception("open-image-models plate detection failed")
            return []
        out: list[tuple[float, BBox]] = []
        for r in results:
            bb = r.bounding_box
            x, y = int(bb.x1), int(bb.y1)
            out.append((float(r.confidence), (x, y, int(bb.x2 - bb.x1), int(bb.y2 - bb.y1))))
        out.sort(key=lambda t: -t[0])
        return [b for _c, b in out[:4]]


class YoloPlateDetector(PlateDetector):
    """YOLO-based plate detector (loads custom weights)."""

    name = "yolo"

    def __init__(self, model_path: str) -> None:
        from ultralytics import YOLO

        self._model = YOLO(model_path)
        logger.info("Loaded YOLO plate detector '%s'", model_path)

    def detect(self, crop: Any) -> list[BBox]:
        try:
            res = self._model.predict(crop, verbose=False, conf=0.25)
        except Exception:  # pragma: no cover
            logger.exception("YOLO plate detection failed")
            return []
        out: list[tuple[float, BBox]] = []
        for r in res:
            boxes = getattr(r, "boxes", None)
            if boxes is None:
                continue
            for i in range(len(boxes)):
                x1, y1, x2, y2 = (float(v) for v in boxes.xyxy[i].tolist())
                conf = float(boxes.conf[i].item())
                out.append((conf, (int(x1), int(y1), int(x2 - x1), int(y2 - y1))))
        out.sort(key=lambda t: -t[0])
        return [b for _c, b in out[:4]]


_detector: PlateDetector | None = None


def get_plate_detector() -> PlateDetector:
    """Cached detector, in preference order:
    1. open-image-models ONNX detector (if installed) — best, purpose-built,
    2. a custom YOLO .pt via AVAP_PLATE_MODEL (if configured & present),
    3. the dependency-free classical-CV contour localizer.
    """
    global _detector
    if _detector is not None:
        return _detector

    if open_image_models_available():
        try:
            _detector = OpenImagePlateDetector(settings.ai_plate_detector_model)
            return _detector
        except Exception:  # pragma: no cover - fall back gracefully
            logger.exception("open-image-models load failed; trying next detector")

    model = settings.ai_plate_model
    if model and Path(model).exists():
        try:
            _detector = YoloPlateDetector(model)
            return _detector
        except Exception:  # pragma: no cover
            logger.exception("Failed to load plate .pt; using contour detector")

    _detector = ContourPlateDetector()
    return _detector
