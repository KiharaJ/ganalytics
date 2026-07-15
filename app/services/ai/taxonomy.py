"""Map detector class labels to AVAP's coarse object categories.

The platform stays generic: a detector emits whatever class names it knows
(COCO, custom wildlife, etc.) and this module folds them into the four streams
the rest of AVAP reasons about — vehicle / human / animal / object. Unknown
labels default to ``object`` so new detector classes never break persistence.
"""
from __future__ import annotations

VEHICLE = frozenset(
    {
        "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        # Open-vocabulary (YOLO-World) labels that are functionally vehicles, so
        # they flow through the vehicle recognizers + class aggregator rather than
        # falling back to the generic 'object' stream. See [[vehicle-class]].
        "van", "minibus", "matatu", "pickup", "lorry", "trailer",
        "ambulance", "fire truck", "fire engine", "police car",
        "excavator", "bulldozer", "crane", "forklift", "tractor",
        "harvester", "combine harvester",
    }
)
HUMAN = frozenset({"person"})
ANIMAL = frozenset(
    {
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
        "zebra", "giraffe",
        # Extended wildlife labels (Phase 3 custom models) folded in here:
        "lion", "leopard", "cheetah", "rhino", "buffalo", "hyena", "wildebeest",
        "impala", "gazelle", "baboon", "monkey", "hippo", "crocodile", "ostrich",
        "vulture", "antelope", "warthog",
    }
)

# Human-facing event names per category when an object first appears.
APPEARANCE_EVENT = {
    "vehicle": "Vehicle Arrived",
    "human": "Person Detected",
    "animal": "Animal Detected",
    "object": "Object Detected",
    "face": "Face Detected",
}


def classify(label: str) -> str:
    """Return one of: vehicle, human, animal, object."""
    key = (label or "").strip().lower()
    if key in VEHICLE:
        return "vehicle"
    if key in HUMAN:
        return "human"
    if key in ANIMAL:
        return "animal"
    return "object"
