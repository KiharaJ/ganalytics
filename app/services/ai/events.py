"""A minimal in-process publish/subscribe event bus.

Phase 2 keeps this in-process and synchronous; the interface (publish/subscribe
by topic) is deliberately the same shape you'd expose over Redis/NATS/MQTT later
for multi-process or multi-site deployments, so subscribers don't change.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

# Well-known topics
TOPIC_FRAME = "frame_processed"     # one per processed frame (camera-level summary)
TOPIC_DETECTION = "detection"       # one per detected/tracked object
TOPIC_TRACK_NEW = "track_new"       # first time a track_id is seen on a camera
TOPIC_RECOGNITION = "recognition"   # async recognition result (e.g. plate OCR)
TOPIC_ACTIVITY = "activity"         # a track's activity changed (moving/stopped…)
TOPIC_PRESENCE = "presence"         # presence arrived / moved / left (with dwell)
TOPIC_OBSERVATION = "observation"   # periodic scene-module metric sample (headcount…)

Handler = Callable[[str, dict[str, Any]], None]


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[str, list[Handler]] = defaultdict(list)

    def subscribe(self, topic: str, handler: Handler) -> None:
        """Subscribe to a topic, or ``"*"`` for all topics."""
        self._subs[topic].append(handler)

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        for handler in (*self._subs.get(topic, ()), *self._subs.get("*", ())):
            try:
                handler(topic, payload)
            except Exception:  # a bad subscriber must not kill the pipeline
                logger.exception("Event handler failed for topic '%s'", topic)
