"""Animal species mapping, with a hook for a fine-tuned wildlife classifier.

The base detector already names common species (elephant, zebra, giraffe, …).
This recognizer normalises that into a ``species`` field. Fine-grained Maasai
Mara species (lion, leopard, cheetah, …) require a fine-tuned classifier run on
the crop — wire it in here without changing the pipeline.
"""
from __future__ import annotations

from typing import Any

from app.services.ai.detector.base import TrackedObject
from app.services.ai.recognition.base import Frame, Recognizer


class AnimalSpeciesRecognizer(Recognizer):
    name = "animal_species"

    def applies_to(self, object_type: str) -> bool:
        return object_type == "animal"

    def recognize(self, crop: Frame, obj: TrackedObject) -> dict[str, Any]:
        label = (obj.label or "").strip()
        if not label:
            return {}
        return {"species": label.title()}
