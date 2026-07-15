"""Start / stop / inspect the AI analysis pipeline per camera."""
from __future__ import annotations

from datetime import datetime

import time

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_role
from app.core import audit
from app.core.security import decode_access_token
from app.database import get_db
from app.models.camera import Camera
from app.models.detection import Detection
from app.models.user import Role, User
from app.services.ai import get_manager
from app.services.ai.detector import (
    get_model_config,
    set_model_config,
    ultralytics_available,
)

router = APIRouter(prefix="/api", tags=["analysis"])


class DetectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    camera_id: int
    track_id: str | None
    object_type: str
    label: str | None
    confidence: float
    bbox_x: float | None
    bbox_y: float | None
    bbox_w: float | None
    bbox_h: float | None
    frame_ts: datetime
    attributes: dict | None   # activity, speed_px_s, colour, plate, …


def _get_camera(db: Session, camera_id: int) -> Camera:
    cam = db.get(Camera, camera_id)
    if cam is None:
        raise HTTPException(status_code=404, detail="Camera not found")
    return cam


@router.post("/cameras/{camera_id}/analysis/start")
def start_analysis(
    camera_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(require_role(Role.OPERATOR)),
) -> dict:
    cam = _get_camera(db, camera_id)
    if not ultralytics_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "AI pipeline unavailable: Ultralytics is not installed. "
                "Install with: pip install ultralytics torch torchvision"
            ),
        )
    source_type = (getattr(cam, "source_type", None) or "rtsp").lower()
    # RTSP cameras need a probed URL; web/HLS sources carry their own stream_url.
    if source_type == "rtsp" and not cam.resolved_rtsp_url:
        raise HTTPException(
            status_code=409,
            detail="Camera not onboarded yet (no resolved RTSP URL). Probe it first.",
        )
    if source_type != "rtsp" and not getattr(cam, "stream_url", None):
        raise HTTPException(
            status_code=409,
            detail=f"Camera source_type={source_type} needs a stream_url.",
        )

    snap = get_manager().start(
        camera_id, cam.resolved_rtsp_url or "",
        scene_type=getattr(cam, "scene_type", None),
        source_type=source_type,
        stream_url=getattr(cam, "stream_url", None),
    )
    audit.record(
        db, action="analysis_started", user_id=user.id, resource="camera",
        resource_id=camera_id,
        ip_address=request.client.host if request.client else None,
    )
    db.commit()
    return {"camera_id": camera_id, "running": True, "stats": snap}


@router.post("/cameras/{camera_id}/analysis/stop")
def stop_analysis(
    camera_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(require_role(Role.OPERATOR)),
) -> dict:
    stopped = get_manager().stop(camera_id)
    audit.record(
        db, action="analysis_stopped", user_id=user.id, resource="camera",
        resource_id=camera_id,
        ip_address=request.client.host if request.client else None,
    )
    db.commit()
    return {"camera_id": camera_id, "stopped": stopped}


@router.get("/cameras/{camera_id}/analysis/status")
def analysis_status(
    camera_id: int,
    _: User = Depends(get_current_user),
) -> dict:
    snap = get_manager().status(camera_id)
    return {"camera_id": camera_id, "running": snap is not None and snap["status"] == "running", "stats": snap}


@router.get("/analysis/status")
def all_analysis_status(_: User = Depends(get_current_user)) -> list[dict]:
    return get_manager().all_status()


class ModelConfig(BaseModel):
    model: str
    confidence: float = 0.3
    classes: str | None = None   # comma-separated class list for YOLO-World


@router.get("/analysis/model")
def get_model(_: User = Depends(get_current_user)) -> dict:
    return get_model_config()


@router.post("/analysis/model")
def set_model(
    payload: ModelConfig,
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(require_role(Role.OPERATOR)),
) -> dict:
    """Switch the detection model/confidence; running analyses restart to apply."""
    cfg = set_model_config(payload.model, payload.confidence, payload.classes)
    restarted = get_manager().restart_running()
    audit.record(
        db, action="model_changed", user_id=user.id,
        ip_address=request.client.host if request.client else None,
        detail=f"model={cfg['model']} conf={cfg['confidence']}",
    )
    db.commit()
    return {**cfg, "restarted_cameras": restarted}


def _auth_from_token(token: str | None, db: Session) -> User:
    """Authenticate from a query-string token (browsers can't set headers on
    <img> requests). Mirrors the bearer-token validation."""
    if not token:
        raise HTTPException(status_code=401, detail="token query parameter required")
    try:
        user_id = int(decode_access_token(token)["sub"])
    except Exception:
        raise HTTPException(status_code=401, detail="invalid token")
    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise HTTPException(status_code=401, detail="invalid token")
    return user


@router.get("/cameras/{camera_id}/preview.mjpg")
def preview_stream(
    camera_id: int,
    token: str | None = None,
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Live MJPEG stream of annotated frames (bounding boxes) for a camera that
    is currently under analysis. Embed via <img src=".../preview.mjpg?token=…">."""
    _auth_from_token(token, db)
    manager = get_manager()
    if not manager.is_running(camera_id):
        raise HTTPException(status_code=409, detail="Analysis is not running for this camera")

    def frames():
        last = None
        while manager.is_running(camera_id):
            jpeg = manager.latest_jpeg(camera_id)
            if jpeg is not None and jpeg is not last:
                last = jpeg
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                    + jpeg + b"\r\n"
                )
            time.sleep(0.03)   # poll faster than the source fps so frames ship promptly (low latency)

    return StreamingResponse(
        frames(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


@router.get("/cameras/{camera_id}/presences")
def camera_presences(
    camera_id: int,
    _: User = Depends(get_current_user),
) -> dict:
    """Active presences with dwell time + live counts (deduped per object)."""
    snap = get_manager().presences(camera_id)
    return snap or {"active": [], "counts": {}, "people_present": 0,
                    "total_present": 0, "people_total": 0, "totals": {}}


@router.get("/scenes")
def list_scenes(_: User = Depends(get_current_user)) -> list[dict]:
    """Available scene modules (for the onboarding UI)."""
    from app.services.ai.scenes import scene_catalog
    return scene_catalog()


@router.get("/cameras/{camera_id}/observations")
def camera_observations(
    camera_id: int,
    metric: str = "headcount",
    since: datetime | None = None,
    limit: int = Query(500, le=5000),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> dict:
    """Scene-module metric history for a camera (e.g. livestock headcount over time)
    plus the latest sample. Timeseries of Observation rows for the given metric."""
    from app.models.observation import Observation

    q = db.query(Observation).filter(
        Observation.camera_id == camera_id, Observation.metric == metric)
    if since:
        q = q.filter(Observation.observed_at >= since)
    rows = q.order_by(Observation.observed_at.desc()).limit(limit).all()
    series = [{"observed_at": r.observed_at.isoformat() if r.observed_at else None,
               "label": r.label, "value": r.value, "payload": r.payload}
              for r in rows]
    latest = next((r for r in rows if r.label == "total"), rows[0] if rows else None)
    return {
        "camera_id": camera_id, "metric": metric, "count": len(series),
        "latest": ({"observed_at": latest.observed_at.isoformat() if latest.observed_at else None,
                    "value": latest.value, "payload": latest.payload} if latest else None),
        "series": series,
    }


@router.get("/cameras/{camera_id}/detections", response_model=list[DetectionOut])
def recent_detections(
    camera_id: int,
    object_type: str | None = None,
    limit: int = Query(100, le=500),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> list[Detection]:
    q = db.query(Detection).filter(Detection.camera_id == camera_id)
    if object_type:
        q = q.filter(Detection.object_type == object_type)
    return q.order_by(Detection.id.desc()).limit(limit).all()
