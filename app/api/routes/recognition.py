"""Read endpoints for Phase 3 recognition results."""
from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.database import get_db
from app.models.detection import Animal, Human, LicensePlate, Vehicle
from app.models.user import User

router = APIRouter(prefix="/api", tags=["recognition"])


class VehicleOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    track_id: str | None
    vehicle_type: str | None
    make: str | None
    model: str | None
    year_estimate: int | None
    color: str | None
    color_confidence: float | None
    has_trailer: bool | None
    classification: str | None
    created_at: datetime


class PlateOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    vehicle_id: int | None
    plate_text: str | None
    country: str | None
    plate_type: str | None
    ocr_confidence: float | None
    created_at: datetime


class AnimalOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    track_id: str | None
    species: str | None
    herd_size: int | None
    confidence: float | None
    created_at: datetime


class HumanOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    track_id: str | None
    age_band_estimate: str | None
    activity: str | None
    has_safety_gear: bool | None
    confidence: float | None
    created_at: datetime


@router.get("/vehicles", response_model=list[VehicleOut])
def list_vehicles(
    limit: int = Query(100, le=500),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> list[Vehicle]:
    return db.query(Vehicle).order_by(Vehicle.id.desc()).limit(limit).all()


@router.get("/license-plates")
def list_plates(
    limit: int = Query(100, le=500),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> list[dict]:
    """Plates with their vehicle's identity (make/model/colour) joined on, so the
    plates panel can show 'KDG234M — White Toyota Land Cruiser'."""
    rows = (
        db.query(LicensePlate, Vehicle)
        .outerjoin(Vehicle, LicensePlate.vehicle_id == Vehicle.id)
        .order_by(LicensePlate.id.desc())
        .limit(limit)
        .all()
    )
    out = []
    for p, v in rows:
        out.append({
            "id": p.id, "vehicle_id": p.vehicle_id, "plate_text": p.plate_text,
            "country": p.country, "plate_type": p.plate_type,
            "ocr_confidence": p.ocr_confidence,
            "created_at": p.created_at.isoformat() if p.created_at else None,
            "color": v.color if v else None,
            "vehicle_type": v.vehicle_type if v else None,
            "make": v.make if v else None,
            "model": v.model if v else None,
            "year_estimate": v.year_estimate if v else None,
        })
    return out


@router.get("/animals", response_model=list[AnimalOut])
def list_animals(
    limit: int = Query(100, le=500),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> list[Animal]:
    return db.query(Animal).order_by(Animal.id.desc()).limit(limit).all()


@router.get("/humans", response_model=list[HumanOut])
def list_humans(
    limit: int = Query(100, le=500),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> list[Human]:
    return db.query(Human).order_by(Human.id.desc()).limit(limit).all()
