"""Process-wide registry of running camera pipelines.

A single ``PipelineManager`` instance (``get_manager()``) owns the shared event
bus, wires up persistence once, and starts/stops one ``CameraPipeline`` per
camera. The API and app lifespan both talk to this singleton.
"""
from __future__ import annotations

import logging
import threading

from app.services.ai import persistence
from app.services.ai.events import EventBus
from app.services.ai.pipeline import CameraPipeline

logger = logging.getLogger(__name__)


class PipelineManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pipelines: dict[int, CameraPipeline] = {}
        self._urls: dict[int, str] = {}   # camera_id -> rtsp url (for restart)
        # camera_id -> (scene_type, source_type, stream_url) for restart.
        self._sources: dict[int, tuple[str | None, str, str | None]] = {}
        self.bus = EventBus()
        persistence.register(self.bus)

    def start(self, camera_id: int, rtsp_url: str, scene_type: str | None = None,
              source_type: str = "rtsp", stream_url: str | None = None) -> dict:
        with self._lock:
            existing = self._pipelines.get(camera_id)
            if existing and existing.is_alive():
                return existing.stats.snapshot()
            from app.services.ai.scenes import get_scene
            pipeline = CameraPipeline(
                camera_id, rtsp_url, self.bus, scene=get_scene(scene_type),
                source_type=source_type, stream_url=stream_url,
            )
            self._pipelines[camera_id] = pipeline
            self._urls[camera_id] = rtsp_url
            self._sources[camera_id] = (scene_type, source_type, stream_url)
            pipeline.start()
            logger.info("Started analysis pipeline for camera %s (scene=%s, source=%s)",
                        camera_id, scene_type or "parking", source_type)
            return pipeline.stats.snapshot()

    def stop(self, camera_id: int) -> bool:
        with self._lock:
            pipeline = self._pipelines.pop(camera_id, None)
        if pipeline is None:
            return False
        pipeline.stop()
        pipeline.join(timeout=10)
        return True

    def is_running(self, camera_id: int) -> bool:
        p = self._pipelines.get(camera_id)
        return bool(p and p.is_alive())

    def status(self, camera_id: int) -> dict | None:
        p = self._pipelines.get(camera_id)
        return p.stats.snapshot() if p else None

    def latest_jpeg(self, camera_id: int) -> bytes | None:
        p = self._pipelines.get(camera_id)
        return p.latest_jpeg() if p and p.is_alive() else None

    def presences(self, camera_id: int) -> dict | None:
        p = self._pipelines.get(camera_id)
        return p.presence_snapshot() if p and p.is_alive() else None

    def restart_running(self) -> list[int]:
        """Stop and restart all running pipelines (e.g. after a model change)."""
        with self._lock:
            running = [(cid, self._urls.get(cid), self._sources.get(cid, (None, "rtsp", None)))
                       for cid, p in self._pipelines.items()
                       if p.is_alive() and self._urls.get(cid)]
        restarted = []
        for cid, url, (scene_type, source_type, stream_url) in running:
            self.stop(cid)
            self.start(cid, url, scene_type=scene_type, source_type=source_type,
                       stream_url=stream_url)
            restarted.append(cid)
        return restarted

    def all_status(self) -> list[dict]:
        with self._lock:
            return [p.stats.snapshot() for p in self._pipelines.values()]

    def shutdown(self) -> None:
        with self._lock:
            pipelines = list(self._pipelines.values())
            self._pipelines.clear()
        for p in pipelines:
            p.stop()
        for p in pipelines:
            p.join(timeout=10)


_manager: PipelineManager | None = None


def get_manager() -> PipelineManager:
    global _manager
    if _manager is None:
        _manager = PipelineManager()
    return _manager
