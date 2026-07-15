"""Scene modules — per-vertical specializations of the generic engine.

The pipeline (capture → detect → track → dwell/presence → events) is domain-neutral.
A ``SceneModule`` plugs into it and decides the *domain* concerns for a camera:
what to look for, which recognizers to run, and how to turn presences into domain
metrics (Observation rows) and intrusion alerts. Parking is just one scene; the
default. New verticals subclass this and register in ``scenes/__init__.py``.
"""
from __future__ import annotations

import abc

from app.services.ai.recognition.base import Recognizer


class SceneModule(abc.ABC):
    key: str = "generic"
    display_name: str = "Generic"

    def detector_classes(self) -> list[str] | None:
        """Open-vocabulary class list for this scene, or None to use the configured
        detector's native classes (COCO on the default model). Only takes effect
        when the detector is a YOLO-World model; ignored otherwise."""
        return None

    @abc.abstractmethod
    def build_recognizers(self) -> list[Recognizer]:
        """The recognizers to run for this scene (fresh instances each call)."""

    def interest_types(self) -> set[str]:
        """Coarse object_types this scene monitors (for headcount + intrusion)."""
        return set()

    def observe(self, snapshot: dict, now: float) -> list[dict]:
        """Turn a presence snapshot into domain metric samples. Each returned dict
        is one Observation: {metric, label, value, payload}. Default: none."""
        return []

    def intrusions(self, snapshot: dict) -> list[dict]:
        """Objects present that don't belong in this scene → alertable events. Each
        returned dict is {label, object_type}. Default: none."""
        return []
