"""Maintenance endpoints: clear detection history / full reset (admin only)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.api.deps import require_role
from app.core import audit
from app.database import get_db
from app.models.camera import Camera, CameraStream
from app.models.detection import (
    Animal,
    DetectedObject,
    Detection,
    Human,
    LicensePlate,
    Vehicle,
    VehiclePass,
)
from app.models.event import Alert, Event, SystemLog
from app.models.media import Snapshot, Video
from app.models.user import AuditLog, Role, User
from app.services.ai import get_manager

router = APIRouter(prefix="/api/admin", tags=["admin"])

# Detection/analytics history — everything the pipeline produces. Cameras kept.
_HISTORY_MODELS = [
    Detection, Event, Alert, Vehicle, VehiclePass, LicensePlate,
    Animal, Human, DetectedObject, Snapshot, Video, SystemLog,
]
# Additional models removed on a full reset (cameras + audit trail).
_RESET_EXTRA_MODELS = [CameraStream, Camera, AuditLog]


def _delete_all(db: Session, models) -> dict[str, int]:
    counts: dict[str, int] = {}
    for model in models:
        counts[model.__tablename__] = db.query(model).delete(synchronize_session=False)
    return counts


@router.post("/clear-history")
def clear_history(
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(require_role(Role.ADMIN)),
) -> dict:
    """Delete all detections, events, recognition results and media — keep
    cameras and users. Running pipelines are stopped first."""
    get_manager().shutdown()
    counts = _delete_all(db, _HISTORY_MODELS)
    audit.record(
        db, action="clear_history", user_id=user.id,
        ip_address=request.client.host if request.client else None,
        detail=f"deleted={sum(counts.values())}",
    )
    db.commit()
    return {"scope": "history", "deleted": counts, "total": sum(counts.values())}


@router.post("/clear-all")
def clear_all(
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(require_role(Role.ADMIN)),
) -> dict:
    """Full reset: history + cameras + audit log. Users are preserved."""
    get_manager().shutdown()
    counts = _delete_all(db, _HISTORY_MODELS + _RESET_EXTRA_MODELS)
    # Re-record this action after wiping the audit log so there's a trace.
    audit.record(
        db, action="clear_all", user_id=user.id,
        ip_address=request.client.host if request.client else None,
        detail=f"deleted={sum(counts.values())}",
    )
    db.commit()
    return {"scope": "all", "deleted": counts, "total": sum(counts.values())}
