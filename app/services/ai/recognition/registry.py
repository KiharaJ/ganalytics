"""Builds the active set of recognizers from config + dependency availability."""
from __future__ import annotations

import logging

from app.config import settings
from app.services.ai.recognition.animal import AnimalSpeciesRecognizer
from app.services.ai.recognition.base import Recognizer
from app.services.ai.recognition.color import VehicleColorRecognizer
from app.services.ai.recognition.plate import LicensePlateRecognizer, plate_ocr_available
from app.services.ai.recognition.trailer import TrailerRecognizer
from app.services.ai.recognition.vehicle import VehicleTypeRecognizer
from app.services.ai.recognition.vehicle_classifier import (
    VehicleClassifierRecognizer,
    vehicle_classifier_available,
)

logger = logging.getLogger(__name__)


def build_recognizers() -> list[Recognizer]:
    if not settings.ai_enable_recognition:
        return []

    recognizers: list[Recognizer] = [
        VehicleTypeRecognizer(),
        AnimalSpeciesRecognizer(),
    ]
    if settings.ai_enable_color:
        recognizers.append(VehicleColorRecognizer())
    if settings.ai_enable_trailer:
        recognizers.append(TrailerRecognizer())
    if settings.ai_enable_plate_ocr:
        if plate_ocr_available():
            recognizers.append(LicensePlateRecognizer())
        else:
            logger.info("Plate OCR enabled but no OCR backend installed — skipping.")
    if settings.ai_enable_makemodel or settings.ai_enable_body_style or settings.ai_enable_brand:
        if vehicle_classifier_available():
            recognizers.append(VehicleClassifierRecognizer())
        else:
            logger.info("Make/model + body-style enabled but no classifier model "
                        "configured — skipping.")
    # CLIP zero-shot make (brand-level; no trained model needed). Only if open-clip is installed.
    if settings.ai_enable_make_clip:
        try:
            import clip  # noqa: F401  (openai/CLIP)
            from app.services.ai.recognition.make_clip import VehicleMakeClipRecognizer
            recognizers.append(VehicleMakeClipRecognizer(min_conf=settings.ai_make_clip_min_conf))
        except Exception:
            logger.info("CLIP make recognizer enabled but 'clip' not installed — skipping.")

    logger.info("Active recognizers: %s", [r.name for r in recognizers])
    return recognizers


def run_recognizers(
    recognizers: list[Recognizer], crop, obj
) -> dict:
    """Run every applicable recognizer over a crop, merging their attributes."""
    attrs: dict = {}
    for r in recognizers:
        if not r.applies_to(obj.object_type):
            continue
        try:
            attrs.update(r.recognize(crop, obj))
        except Exception:  # a faulty recognizer must not break the pipeline
            logger.exception("Recognizer '%s' failed", r.name)
    return attrs
