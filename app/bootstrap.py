"""First-run bootstrap: create an admin user if the system has none."""
from __future__ import annotations

import logging

from app.config import settings
from app.core.security import hash_password
from app.database import SessionLocal
from app.models.user import Role, User

logger = logging.getLogger(__name__)


def ensure_bootstrap_admin() -> None:
    db = SessionLocal()
    try:
        if db.query(User).count() > 0:
            return
        admin = User(
            email=settings.bootstrap_admin_email,
            full_name="Bootstrap Admin",
            role=Role.ADMIN,
            hashed_password=hash_password(settings.bootstrap_admin_password),
        )
        db.add(admin)
        db.commit()
        logger.warning(
            "Created bootstrap admin '%s'. CHANGE THIS PASSWORD IMMEDIATELY.",
            settings.bootstrap_admin_email,
        )
    finally:
        db.close()
