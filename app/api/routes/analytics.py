"""Phase 4 analytics endpoints: summary, trends, heatmaps, historical search."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.database import get_db
from app.models.user import User
from app.services import analytics

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("/summary")
def get_summary(
    camera_id: int | None = None,
    since: str | None = None,
    until: str | None = None,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> dict:
    return analytics.summary(db, camera_id, since, until)


@router.get("/timeseries")
def get_timeseries(
    metric: str = Query("detections"),
    interval: str = Query("hour"),
    camera_id: int | None = None,
    since: str | None = None,
    until: str | None = None,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> dict:
    try:
        return analytics.timeseries(db, metric, interval, camera_id, since, until)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.get("/heatmap")
def get_heatmap(
    camera_id: int,
    since: str | None = None,
    until: str | None = None,
    grid: int = Query(16, ge=2, le=64),
    object_type: str | None = None,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> dict:
    return analytics.heatmap(db, camera_id, since, until, grid, object_type)


@router.get("/search")
def get_search(
    q: str | None = None,
    object_type: str | None = None,
    color: str | None = None,
    plate: str | None = None,
    species: str | None = None,
    make: str | None = None,
    model: str | None = None,
    classification: str | None = None,
    camera_id: int | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int = Query(100, le=500),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> dict:
    return analytics.search(
        db, q=q, object_type=object_type, color=color, plate=plate,
        species=species, make=make, model=model, classification=classification,
        camera_id=camera_id, since=since, until=until, limit=limit,
    )
