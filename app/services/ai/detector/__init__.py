"""Detector factory — the single place that knows concrete detector classes."""
from __future__ import annotations

from app.config import settings
from app.services.ai.detector.base import Detector, TrackedObject


def ultralytics_available() -> bool:
    try:
        import ultralytics  # noqa: F401
        return True
    except ImportError:
        return False


# Runtime overrides for model/confidence (set via the API, survive until the
# server restarts; fall back to config defaults).
_overrides: dict = {}


def set_model_config(
    model: str | None = None,
    confidence: float | None = None,
    classes: str | None = None,
) -> dict:
    if model is not None:
        _overrides["model"] = model
    if confidence is not None:
        _overrides["confidence"] = confidence
    if classes is not None:
        _overrides["classes"] = classes
    return get_model_config()


def get_model_config() -> dict:
    return {
        "model": _overrides.get("model", settings.ai_model),
        "confidence": _overrides.get("confidence", settings.ai_confidence),
        "classes": _overrides.get("classes", settings.ai_world_classes),
    }


def resolve_device(pref: str | None) -> str:
    """Resolve AVAP_AI_DEVICE. 'auto' (or empty) picks the fastest available backend —
    CUDA (NVIDIA GPU) > MPS (Apple Silicon) > CPU — so a GPU is used automatically when the
    engine runs on a GPU host, with no config change. An explicit value ('cpu'/'cuda'/'0'/…)
    is honoured as-is."""
    if pref and pref.lower() != "auto":
        return pref
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        # NOTE: MPS (Apple Metal) is deliberately NOT auto-selected — YOLO inference on MPS can hang
        # here. Force it explicitly (AVAP_AI_DEVICE=mps) to try it; 'auto' stays on the safe path.
    except Exception:  # pragma: no cover - torch missing / probe failure → CPU
        pass
    return "cpu"


def build_detector(
    model_name: str | None = None,
    confidence: float | None = None,
    device: str | None = None,
    classes: list[str] | None = None,
) -> Detector:
    """Construct a fresh detector (with its own tracker state) for one camera.
    A model name containing 'world' builds an open-vocabulary YOLO-World detector
    using ``classes`` if given, else the configured class list. ``classes`` is
    ignored for a standard (COCO) detector, which has a fixed vocabulary."""
    cfg = get_model_config()
    model = model_name or cfg["model"]
    conf = confidence if confidence is not None else cfg["confidence"]
    dev = resolve_device(device or settings.ai_device)

    if "world" in model.lower():
        from app.services.ai.detector.yolo import YoloWorldDetector

        class_list = classes or [c.strip() for c in (cfg["classes"] or "").split(",") if c.strip()]
        return YoloWorldDetector(
            model_name=model, classes=class_list, confidence=conf,
            device=dev, tracker=settings.ai_tracker, imgsz=settings.ai_imgsz,
        )

    from app.services.ai.detector.yolo import UltralyticsYOLODetector

    return UltralyticsYOLODetector(
        model_name=model, confidence=conf, device=dev,
        tracker=settings.ai_tracker, imgsz=settings.ai_imgsz,
    )


__all__ = [
    "Detector", "TrackedObject", "build_detector", "ultralytics_available",
    "set_model_config", "get_model_config",
]
