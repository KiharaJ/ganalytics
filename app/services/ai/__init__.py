"""AVAP AI pipeline (Phase 2): detection, tracking, event bus, persistence."""
from app.services.ai.detector import build_detector, ultralytics_available
from app.services.ai.manager import PipelineManager, get_manager

__all__ = ["build_detector", "ultralytics_available", "PipelineManager", "get_manager"]
