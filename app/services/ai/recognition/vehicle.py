"""Vehicle type / body-style mapping, with a hook for make/model classifiers.

Body type is derived from the detector label (deterministic, no model). Make,
model and year require a fine-grained classifier (e.g. a CompCars-trained
network); that is exposed as a clear extension point rather than faked.
"""
from __future__ import annotations

from typing import Any

from app.services.ai.detector.base import TrackedObject
from app.services.ai.recognition.base import Frame, Recognizer

# Detector label -> coarse body/type bucket.
_BODY_BY_LABEL = {
    "car": "Car",
    "truck": "Truck",
    "bus": "Bus",
    "motorcycle": "Motorcycle",
    "bicycle": "Bicycle",
    "train": "Train",
    "airplane": "Aircraft",
    "boat": "Boat",
}


class VehicleTypeRecognizer(Recognizer):
    name = "vehicle_type"

    def applies_to(self, object_type: str) -> bool:
        return object_type == "vehicle"

    def recognize(self, crop: Frame, obj: TrackedObject) -> dict[str, Any]:
        body = _BODY_BY_LABEL.get((obj.label or "").lower(), "Vehicle")
        # make / model / year intentionally omitted — see module docstring.
        return {"vehicle_type": body}
