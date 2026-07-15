"""Livestock scene — barns, pastures, feedlots.

Counts animals rather than reading plates: it samples a live headcount per species
from the presence snapshot, and flags intrusions (a person, dog or vehicle in the
enclosure). Cow / sheep / horse are native COCO classes, so this works on the
default detector today; a YOLO-World model widens the vocabulary (goat, chicken…).
"""
from __future__ import annotations

from app.services.ai.recognition.animal import AnimalSpeciesRecognizer
from app.services.ai.recognition.base import Recognizer
from app.services.ai.scenes.base import SceneModule

# Animals we count as livestock (raw detector labels).
LIVESTOCK = {"cow", "sheep", "goat", "horse", "pig", "chicken", "duck", "turkey",
             "donkey", "llama", "alpaca"}
# Things that should not be roaming the enclosure unremarked.
INTRUDERS = {"person", "dog", "car", "truck", "motorcycle", "bear"}


def _species(item: dict) -> str:
    """The animal's species from a presence item: prefer the raw detector label
    (``kind``), else the last word of the display label ('Black Cow #1' → 'cow')."""
    kind = (item.get("kind") or "").strip().lower()
    if kind:
        return kind
    label = (item.get("label") or "animal").split("(")[0].strip().lower()
    return label.split("#")[0].strip().split()[-1] if label else "animal"


class LivestockScene(SceneModule):
    key = "livestock"
    display_name = "Livestock / Barn"

    def detector_classes(self) -> list[str] | None:
        return sorted(LIVESTOCK | {"person", "dog"})

    def build_recognizers(self) -> list[Recognizer]:
        # No plate/colour/make — just the (cheap, label-based) species mapping.
        return [AnimalSpeciesRecognizer()]

    def interest_types(self) -> set[str]:
        return {"animal"}

    def observe(self, snapshot: dict, now: float) -> list[dict]:
        counts: dict[str, int] = {}
        for p in snapshot.get("active", []):
            if p.get("object_type") != "animal":
                continue
            sp = _species(p)
            counts[sp] = counts.get(sp, 0) + 1
        out = [{"metric": "headcount", "label": sp, "value": float(n),
                "payload": {"species": sp}} for sp, n in sorted(counts.items())]
        out.append({"metric": "headcount", "label": "total",
                    "value": float(sum(counts.values())), "payload": dict(counts)})
        return out

    def intrusions(self, snapshot: dict) -> list[dict]:
        res = []
        for p in snapshot.get("active", []):
            ot = p.get("object_type")
            kind = (p.get("kind") or "").strip().lower()
            if ot in ("human", "vehicle") or kind in INTRUDERS:
                res.append({"label": p.get("label") or kind or ot, "object_type": ot})
        return res
