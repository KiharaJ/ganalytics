"""Recognizer plug-in interface.

A recognizer enriches an already-detected object by inspecting its image crop
(e.g. vehicle colour, license-plate text, animal species). Keeping the contract
tiny — ``applies_to`` + ``recognize`` returning a flat attribute dict — is what
lets new recognizers be added without touching the pipeline or persistence.
"""
from __future__ import annotations

import abc
from typing import Any

from app.services.ai.detector.base import TrackedObject

# A frame crop is a numpy BGR array; typed loosely to avoid importing numpy here.
Frame = Any


class Recognizer(abc.ABC):
    #: short stable identifier, used in logs and attribute provenance
    name: str = "recognizer"
    #: slow recognizers (e.g. OCR) run off the capture thread; fast ones inline
    #: so their results persist immediately even if analysis is stopped quickly.
    is_async: bool = False

    @abc.abstractmethod
    def applies_to(self, object_type: str) -> bool:
        """Whether this recognizer should run for the given coarse category."""

    @abc.abstractmethod
    def recognize(self, crop: Frame, obj: TrackedObject) -> dict[str, Any]:
        """Return a flat dict of attributes to merge onto the object. Must never
        raise for normal inputs — return ``{}`` when nothing is found."""
