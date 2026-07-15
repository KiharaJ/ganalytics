"""Detector interface and the DTO it returns.

Keeping this tiny and implementation-free is what makes the platform
model-agnostic: pipelines depend only on ``Detector.track`` + ``TrackedObject``,
so YOLO can be swapped for RT-DETR, Grounding DINO, etc. without touching the
pipeline, event bus, or persistence layers.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any


@dataclass
class TrackedObject:
    label: str                       # raw class name from the model
    object_type: str                 # vehicle/human/animal/object (taxonomy)
    confidence: float
    bbox: tuple[float, float, float, float]  # x, y, w, h in pixels
    track_id: str | None = None      # stable across frames; None if untracked


class Detector(abc.ABC):
    """Detect + track objects in a single BGR frame (numpy array)."""

    @abc.abstractmethod
    def track(self, frame: Any) -> list[TrackedObject]:
        ...

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        ...
