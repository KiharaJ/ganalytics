"""Trailer presence via bounding-box geometry — CPU-only, no model.

A towed unit (car + trailer, truck + trailer, articulated rig) makes a vehicle's
bounding box far wider relative to its height than a standalone vehicle. This is a
deliberately conservative heuristic: it flags a trailer only when the width:height
ratio clears a high threshold, and exposes a confidence derived from the margin.

A side or rear-quarter view reads best; a head-on view rarely trips it — which is
correct, since a trailer behind a car is barely visible head-on. Buses, trains and
boats are long by nature, so they are excluded to avoid false positives.

Upgrade hook: swap this for a YOLO-World "trailer" / towed-unit detector when a
true read (not geometry) is needed — the attribute contract stays the same.
"""
from __future__ import annotations

from typing import Any

from app.config import settings
from app.services.ai.detector.base import TrackedObject
from app.services.ai.recognition.base import Frame, Recognizer

# Labels for which a high aspect ratio plausibly indicates a trailer.
_TOWING_LABELS = {"car", "truck", "motorcycle"}


class TrailerRecognizer(Recognizer):
    name = "trailer"

    def applies_to(self, object_type: str) -> bool:
        return object_type == "vehicle"

    def recognize(self, crop: Frame, obj: TrackedObject) -> dict[str, Any]:
        label = (obj.label or "").lower()
        if label not in _TOWING_LABELS:
            return {}  # don't assert anything for buses/trains/boats/bicycles
        _, _, w, h = obj.bbox
        if not h or h <= 0:
            return {}
        ratio = float(w) / float(h)
        thresh = settings.ai_trailer_aspect_ratio
        has_trailer = ratio >= thresh
        # Confidence scales with how far the ratio sits from the threshold.
        conf = max(0.0, min(1.0, abs(ratio - thresh) / thresh))
        return {"has_trailer": has_trailer, "trailer_confidence": round(conf, 3)}
