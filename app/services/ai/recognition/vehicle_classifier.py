"""Fine-grained vehicle classification — make/model/year + body style.

An async recognizer (it runs an ONNX forward pass, so it belongs off the capture
thread, exactly like plate OCR) that enriches a vehicle crop with:
  * make / model / year_estimate / model_confidence   (make-model classifier)
  * body_style / body_style_confidence                 (body-style classifier)

Each sub-classifier is independent and optional: whichever has a model configured
contributes its fields; with neither configured the recognizer returns ``{}`` and
``vehicle_classifier_available()`` is False, so the registry leaves it out.
"""
from __future__ import annotations

from typing import Any

from app.config import settings
from app.services.ai.detector.base import TrackedObject
from app.services.ai.recognition.base import Frame, Recognizer
from app.services.ai.recognition.classifier import (
    get_body_style_classifier,
    get_brand_classifier,
    get_make_model_classifier,
    parse_make_model,
)


def vehicle_classifier_available() -> bool:
    mm = get_make_model_classifier()
    bs = get_body_style_classifier()
    br = get_brand_classifier()
    return bool((mm and mm.available()) or (bs and bs.available()) or (br and br.available()))


class VehicleClassifierRecognizer(Recognizer):
    name = "vehicle_classifier"
    is_async = True  # ONNX inference is slow — run off the capture thread

    def applies_to(self, object_type: str) -> bool:
        return object_type == "vehicle"

    def recognize(self, crop: Frame, obj: TrackedObject) -> dict[str, Any]:
        if crop is None or getattr(crop, "size", 0) == 0:
            return {}
        out: dict[str, Any] = {}
        min_conf = settings.ai_classifier_min_conf

        mm = get_make_model_classifier()
        if mm and mm.available():
            label, conf = mm.classify(crop)
            if label and conf >= min_conf:
                make, model, year = parse_make_model(label)
                if make:
                    out["make"] = make
                    out["make_basis"] = "make_model"
                if model:
                    out["model"] = model
                if year:
                    out["year_estimate"] = year
                out["model_confidence"] = round(conf, 3)

        # Brand-from-logo: market-agnostic, so it rescues `make` when the fine
        # make/model net (often US-market) couldn't commit to one. Gate on the
        # top-1/top-2 margin — a clear leader is trustworthy even at lower absolute
        # confidence (49-way classification dilutes peak probability).
        br = get_brand_classifier()
        if br and br.available() and not out.get("make"):
            label, p1, p2 = br.classify2(crop)
            if label and p1 >= settings.ai_brand_min_conf and p1 >= settings.ai_brand_margin * p2:
                out["make"] = label
                out["make_confidence"] = round(p1, 3)
                out["make_basis"] = "logo"

        bs = get_body_style_classifier()
        if bs and bs.available():
            label, conf = bs.classify(crop)
            if label and conf >= min_conf:
                out["body_style"] = label
                out["body_style_confidence"] = round(conf, 3)

        return out
