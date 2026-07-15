"""Helper to append audit-log entries."""
from __future__ import annotations

from sqlalchemy.orm import Session

from app.models.user import AuditLog


def record(
    db: Session,
    *,
    action: str,
    user_id: int | None = None,
    resource: str | None = None,
    resource_id: str | int | None = None,
    ip_address: str | None = None,
    detail: str | None = None,
) -> AuditLog:
    """Create and flush an audit entry. Caller controls the commit."""
    entry = AuditLog(
        action=action,
        user_id=user_id,
        resource=resource,
        resource_id=str(resource_id) if resource_id is not None else None,
        ip_address=ip_address,
        detail=detail,
    )
    db.add(entry)
    db.flush()
    return entry
