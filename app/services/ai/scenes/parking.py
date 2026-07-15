"""Parking / vehicle scene — the original behaviour, unchanged.

Delegates to the existing detector + recognizer wiring so the vehicle pipeline
(plate OCR, colour, make/model, vehicle passes, the NaturePaaS integration
contract) is byte-for-byte what it was before scene modules existed. This is the
default scene, so any camera without an explicit scene keeps working exactly.
"""
from __future__ import annotations

from app.services.ai.recognition.base import Recognizer
from app.services.ai.recognition.registry import build_recognizers
from app.services.ai.scenes.base import SceneModule


class ParkingScene(SceneModule):
    key = "parking"
    display_name = "Parking / Vehicles"

    def detector_classes(self) -> list[str] | None:
        return None  # keep the configured detector's classes (world list or COCO)

    def build_recognizers(self) -> list[Recognizer]:
        return build_recognizers()  # full vehicle recognizer set

    def interest_types(self) -> set[str]:
        return {"vehicle"}

    # Parking records vehicle passes via the existing persistence subscriber — it
    # does not emit generic Observations, so observe()/intrusions() stay empty.
