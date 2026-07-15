"""ORM models. Importing this package registers all mappers on ``Base``."""
from app.models.base import Base, TimestampMixin
from app.models.camera import Camera, CameraStatus, CameraStream
from app.models.detection import (
    Animal,
    Detection,
    DetectedObject,
    Human,
    LicensePlate,
    Vehicle,
    VehiclePass,
)
from app.models.event import Alert, Event, Severity, SystemLog
from app.models.media import Snapshot, Video
from app.models.observation import Observation
from app.models.rule import Rule
from app.models.user import AuditLog, Role, User

__all__ = [
    "Base",
    "TimestampMixin",
    "Camera",
    "CameraStatus",
    "CameraStream",
    "Detection",
    "Vehicle",
    "VehiclePass",
    "LicensePlate",
    "Animal",
    "Human",
    "DetectedObject",
    "Snapshot",
    "Video",
    "Event",
    "Alert",
    "Severity",
    "SystemLog",
    "Observation",
    "Rule",
    "User",
    "Role",
    "AuditLog",
]
