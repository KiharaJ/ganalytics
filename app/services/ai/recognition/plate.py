"""License-plate detection + OCR via EasyOCR (CPU, lazily loaded).

This is a pragmatic plate reader: it OCRs the lower region of the vehicle crop
(where plates usually sit), then keeps the best plate-shaped token. It handles
the common East-African formats well enough to demonstrate the pipeline; a
dedicated plate-detector + region rectification is the Phase 3+ upgrade path.
EasyOCR is optional — absent, the recognizer simply returns nothing.
"""
from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any

from app.config import settings
from app.services.ai.detector.base import TrackedObject
from app.services.ai.recognition.base import Frame, Recognizer

logger = logging.getLogger(__name__)

# Loose plate token: 4-10 alphanumerics, must contain at least one letter+digit.
_PLATE_RE = re.compile(r"^[A-Z0-9]{4,10}$")
# Minimum OCR confidence to accept a plate read — cuts low-confidence garbage.
_MIN_PLATE_CONF = 0.30

# Country guess from the leading letter(s) of East-African civilian plates.
_COUNTRY_PREFIX = {
    "K": "Kenya", "T": "Tanzania", "U": "Uganda", "R": "Rwanda",
}

# Position templates for the plate formats we can correct against. 'A' = letter,
# 'N' = digit. A country with NO template here is left exactly as OCR'd — so a
# plate from an unmodelled country is never coerced into a shape it doesn't have.
# Kenya civilian (KAA 123A) and the older KXX 123X are both letter³-digit³-letter.
_PLATE_TEMPLATES: dict[str, tuple[str, ...]] = {
    "Kenya": ("AAANNNA",),
    "Uganda": ("AAANNNA",),   # UAA 123A
    "Rwanda": ("AAANNNA",),   # RAA 123A
}
# OCR glyph confusions, resolved BY POSITION CLASS: a char that should be a letter
# but reads as a digit is pushed to its look-alike letter, and vice-versa. Only ever
# applied to a character that VIOLATES the template — a valid char is never touched.
_TO_ALPHA = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2",
             "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}


def correct_plate_text(text: str, country: str | None) -> str:
    """Nudge OCR class-confusions into line with a KNOWN country's plate format
    (e.g. a letter slot reading '5' → 'S', a digit slot reading 'B' → '8'). No-op
    when the country is unknown/unmodelled or no template matches the length, so
    foreign plates pass through unchanged. Never alters a character that already
    fits its slot — this fixes letter↔digit swaps, not letter↔letter misreads."""
    if not text or not country:
        return text
    templates = _PLATE_TEMPLATES.get(country)
    if not templates:
        return text
    tpl = next((t for t in templates if len(t) == len(text)), None)
    if tpl is None:
        return text
    out = []
    for ch, cls in zip(text.upper(), tpl):
        if cls == "A" and ch.isdigit():
            ch = _TO_ALPHA.get(ch, ch)
        elif cls == "N" and ch.isalpha():
            ch = _TO_DIGIT.get(ch, ch)
        out.append(ch)
    return "".join(out)

_reader = None
_reader_lock = threading.Lock()


def easyocr_available() -> bool:
    try:
        import easyocr  # noqa: F401
        return True
    except ImportError:
        return False


def _get_reader():
    """One shared EasyOCR reader for the process (model load is expensive)."""
    global _reader
    if _reader is None:
        with _reader_lock:
            if _reader is None:
                import easyocr

                langs = [s.strip() for s in settings.ai_plate_ocr_langs.split(",") if s.strip()]
                _reader = easyocr.Reader(langs or ["en"], gpu=False, verbose=False)
                logger.info("EasyOCR reader initialised (langs=%s)", langs)
    return _reader


_fast_ocr = None
_fast_lock = threading.Lock()


def fast_ocr_available() -> bool:
    try:
        import fast_plate_ocr  # noqa: F401
        return True
    except ImportError:
        return False


def plate_ocr_available() -> bool:
    """Plate OCR works if either backend is installed."""
    return fast_ocr_available() or easyocr_available()


def _resolve_ocr_backend() -> tuple[dict, str]:
    """Decide which fast-plate-ocr model to load: a locally fine-tuned ONNX (+ its
    config) when BOTH paths are set and exist, else the hub model. Returns the
    LicensePlateRecognizer kwargs and a human description. Pure/testable — no load."""
    model_path = settings.ai_plate_ocr_model_path
    config_path = settings.ai_plate_ocr_config_path
    if model_path:
        have_model = Path(model_path).is_file()
        have_config = bool(config_path) and Path(config_path).is_file()
        if have_model and have_config:
            return ({"onnx_model_path": model_path, "plate_config_path": config_path},
                    f"fine-tuned {model_path}")
        # A path was configured but is unusable — say why, then fall back to the hub.
        if not have_model:
            logger.warning("Fine-tuned plate OCR model not found at %s; using hub model %s",
                           model_path, settings.ai_plate_ocr_model)
        else:
            logger.warning("Fine-tuned plate OCR model %s set but its config path "
                           "(AVAP_AI_PLATE_OCR_CONFIG_PATH=%r) is missing; using hub model %s",
                           model_path, config_path, settings.ai_plate_ocr_model)
    return ({"hub_ocr_model": settings.ai_plate_ocr_model}, f"hub {settings.ai_plate_ocr_model}")


def _get_fast_ocr():
    """Shared fast-plate-ocr recognizer (purpose-built plate OCR, ONNX/CPU). Prefers a
    locally fine-tuned model when configured (see _resolve_ocr_backend)."""
    global _fast_ocr
    if _fast_ocr is None:
        with _fast_lock:
            if _fast_ocr is None:
                from fast_plate_ocr import LicensePlateRecognizer

                kwargs, desc = _resolve_ocr_backend()
                _fast_ocr = LicensePlateRecognizer(device="cpu", **kwargs)
                logger.info("fast-plate-ocr initialised (%s)", desc)
    return _fast_ocr


def _read_with_fast(region) -> tuple[str | None, float]:
    try:
        # return_confidence=True populates per-character probabilities.
        preds = _get_fast_ocr().run(region, return_confidence=True)
    except Exception as exc:  # pragma: no cover
        logger.debug("fast-plate-ocr failed: %s", exc)
        return None, 0.0
    if not preds:
        return None, 0.0
    pred = preds[0]
    token = re.sub(r"[^A-Za-z0-9]", "", (pred.plate or "")).upper()
    if not _looks_like_plate(token):
        return None, 0.0
    # Confidence = mean probability over the recognised (non-pad) characters.
    conf = 0.0
    cp = getattr(pred, "char_probs", None)
    try:
        import numpy as np

        probs = np.asarray(cp, dtype=float).ravel()
        probs = probs[probs > 0]
        if probs.size:
            conf = float(probs[: len(token)].mean()) if len(token) else float(probs.mean())
    except Exception:  # pragma: no cover
        conf = 0.0
    return token, conf


def _read_plate_text(region) -> tuple[str | None, float]:
    """Read a plate from a region using fast-plate-ocr, falling back to EasyOCR."""
    if region is None or getattr(region, "size", 0) == 0:
        return None, 0.0
    if fast_ocr_available():
        text, conf = _read_with_fast(region)
        if text:
            return text, conf
    if easyocr_available():
        return _ocr_plate(_get_reader(), region)
    return None, 0.0


def _guess_country(text: str) -> str | None:
    if not text:
        return None
    return _COUNTRY_PREFIX.get(text[0].upper())


def _looks_like_plate(token: str) -> bool:
    if not _PLATE_RE.match(token):
        return False
    has_alpha = any(c.isalpha() for c in token)
    has_digit = any(c.isdigit() for c in token)
    return has_alpha and has_digit


def _extract(crop, x: int, y: int, w: int, h: int):
    """Crop a detected plate region with a small margin and upscale to a height
    EasyOCR reads well (~96px)."""
    import cv2

    ch, cw = crop.shape[:2]
    mx, my = int(w * 0.08), int(h * 0.25)
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(cw, x + w + mx), min(ch, y + h + my)
    region = crop[y0:y1, x0:x1]
    if region.size == 0:
        return crop
    rh = region.shape[0]
    if 0 < rh < 96:
        scale = 96 / rh
        region = cv2.resize(region, (int(region.shape[1] * scale), 96),
                            interpolation=cv2.INTER_CUBIC)
    return region


def _lower_band(crop):
    """Lower ~70% of the vehicle crop, upscaled — the localizer-free fallback."""
    import cv2

    h, w = crop.shape[:2]
    region = crop[int(h * 0.3):, :]
    if region.size == 0:
        region = crop
    rh, rw = region.shape[:2]
    if rw < 480:
        scale = min(4.0, 480 / max(rw, 1))
        region = cv2.resize(region, (int(rw * scale), int(rh * scale)),
                            interpolation=cv2.INTER_CUBIC)
    return region


def _ocr_plate(reader, bgr) -> tuple[str | None, float]:
    """Grayscale + CLAHE + OCR a region; return the best plate-shaped token."""
    import cv2

    if bgr is None or getattr(bgr, "size", 0) == 0:
        return None, 0.0
    try:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    except Exception:  # pragma: no cover
        gray = bgr
    try:
        results = reader.readtext(
            gray, detail=1, paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            text_threshold=0.5, low_text=0.3,
        )
    except Exception as exc:  # pragma: no cover
        logger.debug("OCR failed: %s", exc)
        return None, 0.0

    best_text, best_conf = None, 0.0
    for _box, text, conf in results:
        token = re.sub(r"[^A-Za-z0-9]", "", text).upper()
        if _looks_like_plate(token) and conf > best_conf:
            best_text, best_conf = token, float(conf)
    return best_text, best_conf


class LicensePlateRecognizer(Recognizer):
    name = "license_plate"
    is_async = True  # OCR is slow — run off the capture thread

    def applies_to(self, object_type: str) -> bool:
        return object_type == "vehicle"

    def recognize(self, crop: Frame, obj: TrackedObject) -> dict[str, Any]:
        if crop is None or getattr(crop, "size", 0) == 0:
            return {}
        if not plate_ocr_available():
            return {}

        from app.services.ai.recognition.plate_detector import get_plate_detector

        best_text: str | None = None
        best_conf = 0.0
        best_score = 0.0
        cw = crop.shape[1] or 1

        # Stage 1: localize plate region(s), then OCR each tight, upscaled crop. Select by a
        # centrality-weighted score, NOT raw confidence: when two vehicle boxes overlap, the
        # neighbour's plate bleeds into THIS crop's left/right edge — weighting toward the centre
        # (a vehicle's own plate sits mid-width) avoids mis-assigning the neighbour's plate.
        for (x, y, w, h) in get_plate_detector().detect(crop):
            text, conf = _read_plate_text(_extract(crop, x, y, w, h))
            if not text:
                continue
            cx = (x + w / 2) / cw                                  # 0..1 horizontal position in crop
            centrality = 1.0 - min(1.0, abs(cx - 0.5) / 0.5)       # 1 at centre → 0 at the edges
            score = conf * (0.35 + 0.65 * centrality)
            if score > best_score:
                best_text, best_conf, best_score = text, conf, score

        # Stage 2 (fallback): no good localized read -> OCR the lower body band.
        if not best_text or best_conf < _MIN_PLATE_CONF:
            text, conf = _read_plate_text(_lower_band(crop))
            if text and conf > best_conf:
                best_text, best_conf = text, conf

        if not best_text or best_conf < _MIN_PLATE_CONF:
            return {}
        return {
            "plate_text": best_text,
            "plate_confidence": round(best_conf, 3),
            "plate_country": _guess_country(best_text),
        }


def read_frame_plates(frame) -> list[tuple[int, int, int, int, str, float, "str | None"]]:
    """Detect + OCR every plate in the FULL frame → (x, y, w, h, text, conf, country) per plate, in
    frame coordinates. The pipeline then assigns each plate to the vehicle whose box CONTAINS it —
    robust to touching/overlapping vehicle boxes (each plate is one distinct detection, not a
    per-vehicle crop that can swallow a neighbour's plate)."""
    if frame is None or getattr(frame, "size", 0) == 0 or not plate_ocr_available():
        return []
    from app.services.ai.recognition.plate_detector import get_plate_detector

    out: list[tuple[int, int, int, int, str, float, "str | None"]] = []
    try:
        for (x, y, w, h) in get_plate_detector().detect(frame):
            text, conf = _read_plate_text(_extract(frame, x, y, w, h))
            if text and conf >= _MIN_PLATE_CONF:
                out.append((int(x), int(y), int(w), int(h), text, float(conf), _guess_country(text)))
    except Exception:  # pragma: no cover - plate pass must never break the pipeline
        logger.exception("frame plate pass failed")
    return out
