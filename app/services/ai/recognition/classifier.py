"""Generic ONNX image classifier — the CPU backend for make/model and body-style.

This is a thin, model-agnostic adapter: give it an ``.onnx`` classifier and a
labels file and it turns a vehicle crop into ``(label, confidence)``. Like the
plate-OCR backend, it is entirely optional — with no model configured (or
``onnxruntime`` missing) ``available()`` is False and the recognizer that uses it
simply returns nothing. Nothing is ever fabricated.

Expected model contract (the conventional default; adjust via settings):
  * input: a single NCHW float32 tensor, RGB, size ``input_size`` (default 224),
    ImageNet mean/std normalised,
  * output: one logits/probabilities vector over the label set,
  * labels file: JSON list ``["Toyota|Land Cruiser Prado|2014", ...]`` OR a
    newline-delimited text file with one label per line (index = line number).

For make/model labels, the ``Make|Model|Year`` convention lets one classifier
populate make, model and a year estimate; ``Make|Model`` (no year) is also fine.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ImageNet normalisation — the near-universal default for torchvision-trained nets.
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def onnxruntime_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def _load_labels(labels_path: str) -> list[str]:
    p = Path(labels_path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, dict):  # {"0": "label", ...} -> ordered by index
            return [data[k] for k in sorted(data, key=lambda x: int(x))]
        return list(data)
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def parse_make_model(label: str) -> tuple[str | None, str | None, int | None]:
    """Split a ``Make|Model|Year`` (or ``Make Model``) label into parts."""
    if not label:
        return None, None, None
    if "|" in label:
        parts = [s.strip() for s in label.split("|")]
        make = parts[0] or None
        model = parts[1] if len(parts) > 1 and parts[1] else None
        year = None
        if len(parts) > 2 and parts[2].isdigit():
            year = int(parts[2])
        return make, model, year
    # No delimiter: treat the first token as make, the rest as model.
    toks = label.split()
    make = toks[0] if toks else None
    model = " ".join(toks[1:]) or None
    return make, model, None


class OnnxImageClassifier:
    """Lazily-loaded ONNX classifier returning the top-1 ``(label, confidence)``."""

    def __init__(self, model_path: str | None, labels_path: str | None,
                 input_size: int = 224) -> None:
        self._model_path = model_path
        self._labels_path = labels_path
        self._input_size = input_size
        self._session = None
        self._labels: list[str] = []
        self._lock = threading.Lock()
        self._load_failed = False

    def available(self) -> bool:
        """True only if a usable model + labels exist and onnxruntime is present."""
        if self._load_failed or not self._model_path or not self._labels_path:
            return False
        if not onnxruntime_available():
            return False
        return Path(self._model_path).is_file() and Path(self._labels_path).is_file()

    def _ensure_loaded(self) -> bool:
        if self._session is not None:
            return True
        with self._lock:
            if self._session is not None:
                return True
            try:
                import onnxruntime as ort

                self._labels = _load_labels(self._labels_path)  # type: ignore[arg-type]
                self._session = ort.InferenceSession(
                    self._model_path, providers=["CPUExecutionProvider"]
                )
                logger.info("Classifier loaded: %s (%d labels)",
                            self._model_path, len(self._labels))
            except Exception as exc:  # pragma: no cover - bad model/labels file
                logger.warning("Classifier load failed (%s): %s", self._model_path, exc)
                self._load_failed = True
                return False
        return True

    def _preprocess(self, crop):
        import cv2
        import numpy as np

        s = self._input_size
        img = cv2.resize(crop, (s, s), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
        img = (img - np.asarray(_MEAN, "float32")) / np.asarray(_STD, "float32")
        return np.transpose(img, (2, 0, 1))[None, ...]  # NCHW

    def _probs(self, crop):
        """Softmax probability vector for a crop, or None."""
        if crop is None or getattr(crop, "size", 0) == 0:
            return None
        if not self._ensure_loaded():
            return None
        try:
            import numpy as np

            inp = {self._session.get_inputs()[0].name: self._preprocess(crop)}
            logits = np.asarray(self._session.run(None, inp)[0]).ravel()
            if logits.size == 0:
                return None
            e = np.exp(logits - logits.max())
            return e / e.sum()
        except Exception as exc:  # pragma: no cover
            logger.debug("classify failed: %s", exc)
            return None

    def classify(self, crop) -> tuple[str | None, float]:
        """Top-1 ``(label, confidence)``."""
        probs = self._probs(crop)
        if probs is None:
            return None, 0.0
        idx = int(probs.argmax())
        if idx >= len(self._labels):
            return None, 0.0
        return self._labels[idx], float(probs[idx])

    def classify2(self, crop) -> tuple[str | None, float, float]:
        """Top-1 ``(label, p_top1, p_top2)`` — lets callers gate on the *margin*
        between the leader and runner-up (better than an absolute threshold when
        the class count is large, e.g. 49 makes)."""
        probs = self._probs(crop)
        if probs is None:
            return None, 0.0, 0.0
        order = probs.argsort()[::-1]
        i1 = int(order[0])
        if i1 >= len(self._labels):
            return None, 0.0, 0.0
        p2 = float(probs[int(order[1])]) if probs.size > 1 else 0.0
        return self._labels[i1], float(probs[i1]), p2


# ── Cached singletons (one model load per process) ──────────────────────────
_make_model: OnnxImageClassifier | None = None
_body_style: OnnxImageClassifier | None = None
_brand: OnnxImageClassifier | None = None
_factory_lock = threading.Lock()


def get_make_model_classifier() -> OnnxImageClassifier | None:
    global _make_model
    from app.config import settings

    if not settings.ai_enable_makemodel:
        return None
    if _make_model is None:
        with _factory_lock:
            if _make_model is None:
                _make_model = OnnxImageClassifier(
                    settings.ai_makemodel_model, settings.ai_makemodel_labels,
                    settings.ai_makemodel_input,
                )
    return _make_model


def get_body_style_classifier() -> OnnxImageClassifier | None:
    global _body_style
    from app.config import settings

    if not settings.ai_enable_body_style:
        return None
    if _body_style is None:
        with _factory_lock:
            if _body_style is None:
                _body_style = OnnxImageClassifier(
                    settings.ai_body_style_model, settings.ai_body_style_labels,
                    settings.ai_body_style_input,
                )
    return _body_style


def get_brand_classifier() -> OnnxImageClassifier | None:
    global _brand
    from app.config import settings

    if not settings.ai_enable_brand:
        return None
    if _brand is None:
        with _factory_lock:
            if _brand is None:
                _brand = OnnxImageClassifier(
                    settings.ai_brand_model, settings.ai_brand_labels,
                    settings.ai_brand_input,
                )
    return _brand


def reset_classifiers() -> None:
    """Drop cached classifiers (used by tests after patching settings)."""
    global _make_model, _body_style, _brand
    _make_model = None
    _body_style = None
    _brand = None
