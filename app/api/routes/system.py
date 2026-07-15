"""System health, version and network discovery endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app import __version__
from app.api.deps import get_current_user, require_role
from app.database import get_db
from app.models.user import Role, User
from app.services.camera_manager.onvif_discovery import discover_devices

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/health")
def health(db: Session = Depends(get_db)) -> dict:
    """Liveness/readiness probe (public)."""
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:  # pragma: no cover
        db_ok = False
    return {"status": "ok" if db_ok else "degraded", "version": __version__, "database": db_ok}


@router.get("/version")
def version() -> dict:
    return {"name": "GVision", "version": __version__}


@router.post("/discover")
def discover_network(
    timeout_s: int = 4,
    _: User = Depends(require_role(Role.OPERATOR)),
) -> dict:
    """WS-Discovery scan for ONVIF cameras on the local network."""
    ips = discover_devices(timeout_s=timeout_s)
    return {"discovered": ips, "count": len(ips)}
