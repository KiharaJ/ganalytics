"""Vehicle colour recognition via HSV bucketing — CPU-only, no model download.

Samples the central region of the crop (to avoid background/wheels/windows),
classifies each pixel into a named colour bucket, and returns the majority
colour plus a confidence (the winning fraction).
"""
from __future__ import annotations

from typing import Any

from app.services.ai.recognition.base import Frame, Recognizer

# Hue ranges in OpenCV's 0-179 scale -> AVAP colour names.
_HUE_BUCKETS: list[tuple[int, int, str]] = [
    (0, 10, "Red"),
    (11, 20, "Orange"),
    (21, 33, "Yellow"),
    (34, 85, "Green"),
    (86, 100, "Cyan"),
    (101, 130, "Blue"),
    (131, 160, "Purple"),
    (161, 179, "Red"),
]


def _bucket(h: int, s: int, v: int) -> str:
    # Achromatic first: low saturation means white/grey/black regardless of hue.
    if v < 50:
        return "Black"
    if s < 45:
        # White is reserved for genuinely bright bodies; sky glare aside, a grey
        # car's paint sits well below this, so it reads Silver/Grey not White.
        if v >= 205:
            return "White"
        if v >= 150:
            return "Silver"
        return "Grey"
    # Brown is a dark/desaturated orange-red — handle before generic hue lookup.
    if h <= 20 and v < 150:
        return "Brown"
    for lo, hi, name in _HUE_BUCKETS:
        if lo <= h <= hi:
            return name
    return "Unknown"


class VehicleColorRecognizer(Recognizer):
    name = "color"

    def applies_to(self, object_type: str) -> bool:
        return True  # colour helps identify any object (vehicle, person, ball, …)

    def recognize(self, crop: Frame, obj: Any) -> dict[str, Any]:
        try:
            import cv2
            import numpy as np
        except ImportError:  # pragma: no cover
            return {}

        if crop is None or crop.size == 0:
            return {}

        h, w = crop.shape[:2]
        # Sample the lower-central body panel (doors/bumper) — avoids the
        # windscreen/roof glare and the background that skew the colour to White.
        y0, y1 = int(h * 0.45), int(h * 0.80)
        x0, x1 = int(w * 0.25), int(w * 0.75)
        region = crop[y0:y1, x0:x1]
        if region.size == 0:
            region = crop
        region = cv2.resize(region, (48, 48), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)

        counts: dict[str, int] = {}
        for px in hsv.reshape(-1, 3):
            name = _bucket(int(px[0]), int(px[1]), int(px[2]))
            if name == "Unknown":
                continue
            counts[name] = counts.get(name, 0) + 1

        if not counts:
            return {}
        total = sum(counts.values())
        color, n = max(counts.items(), key=lambda kv: kv[1])
        return {"color": color, "color_confidence": round(n / total, 3)}
