"""Read endpoints for events, alerts and audit/system logs.

Events are written by the Phase 2 AI pipeline; these endpoints expose them now
so the dashboard and integrations have a stable contract to build against.
"""
from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_role
from app.database import get_db
from app.models.event import Alert, Event, Severity, SystemLog
from app.models.user import AuditLog, Role, User

router = APIRouter(prefix="/api", tags=["events"])


class EventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    camera_id: int | None
    event_type: str
    severity: Severity
    summary: str | None
    payload: dict | None
    occurred_at: datetime


class AlertOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    event_id: int | None
    rule_name: str | None
    severity: Severity
    message: str | None
    acknowledged_at: datetime | None
    created_at: datetime


@router.get("/events", response_model=list[EventOut])
def list_events(
    camera_id: int | None = None,
    event_type: str | None = None,
    limit: int = Query(100, le=500),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> list[Event]:
    q = db.query(Event)
    if camera_id is not None:
        q = q.filter(Event.camera_id == camera_id)
    if event_type:
        q = q.filter(Event.event_type == event_type)
    return q.order_by(Event.occurred_at.desc()).limit(limit).all()


@router.get("/alerts", response_model=list[AlertOut])
def list_alerts(
    unacknowledged: bool = False,
    limit: int = Query(100, le=500),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> list[Alert]:
    q = db.query(Alert)
    if unacknowledged:
        q = q.filter(Alert.acknowledged_at.is_(None))
    return q.order_by(Alert.created_at.desc()).limit(limit).all()


@router.get("/audit-logs")
def list_audit_logs(
    limit: int = Query(100, le=500),
    db: Session = Depends(get_db),
    _: User = Depends(require_role(Role.ADMIN)),
) -> list[dict]:
    rows = db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "created_at": r.created_at,
            "user_id": r.user_id,
            "action": r.action,
            "resource": r.resource,
            "resource_id": r.resource_id,
            "ip_address": r.ip_address,
            "detail": r.detail,
        }
        for r in rows
    ]


@router.get("/system-logs")
def list_system_logs(
    limit: int = Query(100, le=500),
    db: Session = Depends(get_db),
    _: User = Depends(require_role(Role.OPERATOR)),
) -> list[dict]:
    rows = db.query(SystemLog).order_by(SystemLog.created_at.desc()).limit(limit).all()
    return [
        {
            "id": r.id, "level": r.level, "source": r.source,
            "message": r.message, "created_at": r.created_at,
        }
        for r in rows
    ]
