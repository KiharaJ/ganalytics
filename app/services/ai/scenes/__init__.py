"""Scene module registry. Map a camera's ``scene_type`` to its SceneModule."""
from __future__ import annotations

from app.services.ai.scenes.base import SceneModule
from app.services.ai.scenes.livestock import LivestockScene
from app.services.ai.scenes.parking import ParkingScene

DEFAULT_SCENE = "parking"

_SCENES: dict[str, SceneModule] = {s.key: s for s in (ParkingScene(), LivestockScene())}


def get_scene(scene_type: str | None) -> SceneModule:
    """Resolve a scene by key, falling back to parking (the default, never None)."""
    return _SCENES.get((scene_type or DEFAULT_SCENE).lower(), _SCENES[DEFAULT_SCENE])


def scene_catalog() -> list[dict]:
    """[{key, display_name}] for the onboarding UI / API."""
    return [{"key": s.key, "display_name": s.display_name} for s in _SCENES.values()]


__all__ = ["SceneModule", "get_scene", "scene_catalog", "DEFAULT_SCENE"]
