"""Alert rules engine (Phase 5).

Evaluates user-defined rules against the live presence snapshot each frame and
raises Alerts (persisted) when conditions hold — dwell thresholds, crowd counts,
or appearances — with per-presence/rule dedup, cooldowns, and optional webhook
notification. Rules are cached in memory and reloaded periodically.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import urllib.request

from app.database import SessionLocal
from app.models.event import Alert, Event, Severity
from app.models.rule import Rule

logger = logging.getLogger(__name__)

_RELOAD_EVERY_S = 10.0


class RuleEngine:
    def __init__(self) -> None:
        self._rules: list[dict] = []
        self._last_reload = 0.0
        self._lock = threading.Lock()
        self._fired_dwell: set[tuple[int, int]] = set()   # (rule_id, presence_id)
        self._seen_appear: set[tuple[int, int]] = set()
        self._last_count_fire: dict[int, float] = {}

    # ── rule cache ────────────────────────────────────────────────────────────
    def mark_dirty(self) -> None:
        self._last_reload = 0.0

    def _maybe_reload(self, now: float) -> None:
        if now - self._last_reload < _RELOAD_EVERY_S:
            return
        db = SessionLocal()
        try:
            rules = db.query(Rule).filter(Rule.enabled.is_(True)).all()
            self._rules = [{
                "id": r.id, "name": r.name,
                "object_type": r.object_type, "label_contains": (r.label_contains or "").lower(),
                "min_dwell_seconds": r.min_dwell_seconds or 0,
                "min_count": r.min_count or 0,
                "severity": r.severity, "cooldown_seconds": r.cooldown_seconds or 60,
                "notify": r.notify, "webhook_url": r.webhook_url,
            } for r in rules]
        except Exception:  # pragma: no cover - DB hiccup shouldn't kill pipeline
            logger.exception("Rule reload failed")
        finally:
            db.close()
        self._last_reload = now

    # ── evaluation ────────────────────────────────────────────────────────────
    @staticmethod
    def _matches(rule: dict, a: dict) -> bool:
        if rule["object_type"] and a["object_type"] != rule["object_type"]:
            return False
        if rule["label_contains"] and rule["label_contains"] not in (a["label"] or "").lower():
            return False
        return True

    def evaluate(self, camera_id: int, snapshot: dict, now: float) -> None:
        self._maybe_reload(now)
        if not self._rules:
            return
        active = snapshot.get("active", [])
        active_ids = {a["id"] for a in active}

        for rule in self._rules:
            matching = [a for a in active if self._matches(rule, a)]

            if rule["min_count"] > 0:
                if len(matching) >= rule["min_count"]:
                    if now - self._last_count_fire.get(rule["id"], 0.0) >= rule["cooldown_seconds"]:
                        self._last_count_fire[rule["id"]] = now
                        self._fire(rule, camera_id,
                                   f"{len(matching)} {self._kind(rule)} present (>= {rule['min_count']})")
            elif rule["min_dwell_seconds"] > 0:
                for a in matching:
                    key = (rule["id"], a["id"])
                    if a["dwell_seconds"] >= rule["min_dwell_seconds"] and key not in self._fired_dwell:
                        self._fired_dwell.add(key)
                        self._fire(rule, camera_id,
                                   f"{a['label']} dwelling {a['dwell_seconds']:.0f}s "
                                   f"(>= {rule['min_dwell_seconds']}s)")
            else:  # appearance
                for a in matching:
                    key = (rule["id"], a["id"])
                    if key not in self._seen_appear:
                        self._seen_appear.add(key)
                        self._fire(rule, camera_id, f"{a['label']} detected")

        # Bound memory: drop state for presences no longer active.
        self._fired_dwell = {k for k in self._fired_dwell if k[1] in active_ids}
        self._seen_appear = {k for k in self._seen_appear if k[1] in active_ids}

    @staticmethod
    def _kind(rule: dict) -> str:
        return rule["label_contains"] or rule["object_type"] or "objects"

    # ── firing ────────────────────────────────────────────────────────────────
    def _fire(self, rule: dict, camera_id: int, message: str) -> None:
        sev = rule["severity"] if isinstance(rule["severity"], Severity) else Severity.WARNING
        db = SessionLocal()
        try:
            ev = Event(camera_id=camera_id, event_type="Alert", severity=sev,
                       summary=f"[{rule['name']}] {message}")
            db.add(ev)
            db.flush()
            db.add(Alert(event_id=ev.id, rule_name=rule["name"], severity=sev, message=message))
            db.commit()
        finally:
            db.close()
        logger.info("ALERT [%s] cam %s: %s", rule["name"], camera_id, message)
        if rule["notify"] == "webhook" and rule["webhook_url"]:
            self._notify_webhook(rule["webhook_url"], {
                "rule": rule["name"], "camera_id": camera_id,
                "message": message, "severity": sev.value,
            })

    @staticmethod
    def _notify_webhook(url: str, payload: dict) -> None:
        def _post():
            try:
                req = urllib.request.Request(
                    url, data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"}, method="POST")
                urllib.request.urlopen(req, timeout=5)
            except Exception as exc:  # pragma: no cover - network dependent
                logger.warning("Webhook to %s failed: %s", url, exc)
        threading.Thread(target=_post, daemon=True).start()


_engine: RuleEngine | None = None


def get_rule_engine() -> RuleEngine:
    global _engine
    if _engine is None:
        _engine = RuleEngine()
    return _engine
