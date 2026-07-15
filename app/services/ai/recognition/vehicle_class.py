"""Vehicle class aggregation — Government / Diplomatic / Emergency / Bus / Truck /
Construction / Agricultural / Taxi / Tour.

This is NOT a model. It's a deterministic rule layer that runs *after* the other
recognizers and folds their outputs (plate text, detector/open-vocab label,
branding) into a single ``classification``. Signals are tried in trust order —
the first match wins:

  1. Plate-prefix rules (highest trust): a Kenyan ``GK`` plate is a Government of
     Kenya vehicle; ``CD``/``UN`` are diplomatic. Deterministic.
  2. Detector / open-vocab label: bus/truck/ambulance/excavator/tractor map to a
     functional class (covers YOLO-World machinery, see [[taxonomy]]).
  3. Branding / livery (hook): a known tour-operator name or "TAXI" marks a
     Tour / Taxi vehicle. ``branding`` is unset until branding OCR lands.

Edit the rule tables to tune for a deployment. ``classify_vehicle`` returns a
flat dict (``classification`` / ``class_confidence`` / ``class_basis``) or ``{}``.
"""
from __future__ import annotations

import re
from typing import Any

# 1) Plate-prefix rules — (compiled regex on the cleaned plate, class, basis, conf).
#    Ordered; first match wins. Kenyan series: GK = Government, CD/UN = diplomatic.
PLATE_CLASS_RULES: list[tuple[re.Pattern, str, str, float]] = [
    (re.compile(r"^GK"), "Government", "plate:GK", 0.95),
    (re.compile(r"^CD"), "Diplomatic", "plate:CD", 0.9),
    (re.compile(r"^UN"), "Diplomatic", "plate:UN", 0.9),
]

# Plate classes that should also stamp LicensePlate.plate_type.
PLATE_TYPE_BY_CLASS = {"Government": "government", "Diplomatic": "diplomatic",
                       "Military": "military"}

# 2) Detector / open-vocab label -> (class, confidence). Lower-cased label lookup.
LABEL_CLASS_MAP: dict[str, tuple[str, float]] = {
    "bus": ("Bus", 0.7),
    "minibus": ("Bus", 0.7),
    "matatu": ("Bus", 0.7),
    "truck": ("Truck", 0.6),
    "lorry": ("Truck", 0.6),
    "ambulance": ("Emergency", 0.85),
    "fire truck": ("Emergency", 0.85),
    "fire engine": ("Emergency", 0.85),
    "police car": ("Police", 0.8),
    "excavator": ("Construction", 0.85),
    "bulldozer": ("Construction", 0.85),
    "crane": ("Construction", 0.8),
    "forklift": ("Construction", 0.75),
    "tractor": ("Agricultural", 0.85),
    "harvester": ("Agricultural", 0.85),
    "combine harvester": ("Agricultural", 0.85),
}

# 3) Branding / livery keywords -> class. Matched as substrings (lower-cased).
#    Extend TOUR_OPERATORS with the operators relevant to a site (e.g. Maasai Mara).
TOUR_OPERATORS: tuple[str, ...] = ()
TAXI_KEYWORDS: tuple[str, ...] = ("taxi", "uber", "bolt", "little")


def _clean_plate(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", text or "").upper()


def classify_vehicle(
    label: str | None = None,
    plate_text: str | None = None,
    branding: str | None = None,
) -> dict[str, Any]:
    """Return ``{classification, class_confidence, class_basis}`` or ``{}``."""
    # 1) Plate prefix — most trustworthy.
    if plate_text:
        plate = _clean_plate(plate_text)
        for rx, cls, basis, conf in PLATE_CLASS_RULES:
            if rx.match(plate):
                return {"classification": cls, "class_confidence": conf, "class_basis": basis}

    # 2) Branding / livery.
    if branding:
        b = branding.lower()
        if any(op in b for op in TOUR_OPERATORS):
            return {"classification": "Tour", "class_confidence": 0.8, "class_basis": "branding"}
        if any(k in b for k in TAXI_KEYWORDS):
            return {"classification": "Taxi", "class_confidence": 0.7, "class_basis": "branding"}

    # 3) Detector / open-vocab label.
    lbl = (label or "").strip().lower()
    if lbl in LABEL_CLASS_MAP:
        cls, conf = LABEL_CLASS_MAP[lbl]
        return {"classification": cls, "class_confidence": conf, "class_basis": f"label:{lbl}"}

    return {}


def plate_type_for(classification: str | None) -> str | None:
    """The LicensePlate.plate_type implied by a plate-derived classification."""
    return PLATE_TYPE_BY_CLASS.get(classification or "")
