"""Camera onboarding and management."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_role
from app.core import audit
from app.database import SessionLocal, get_db
from app.models.camera import Camera, CameraStatus, CameraStream
from app.models.media import Snapshot
from app.models.user import Role, User
from app.schemas.camera import (
    CameraCreate,
    CameraOut,
    CameraUpdate,
    ProbeOut,
)
from app.services.camera_manager import probe_camera
from app.services.camera_manager.types import ProbeResult
from app.services.streaming import capture_snapshot, check_stream_health

router = APIRouter(prefix="/api/cameras", tags=["cameras"])


# ── helpers ─────────────────────────────────────────────────────────────────
def _result_to_probe_out(r: ProbeResult) -> ProbeOut:
    return ProbeOut(
        reachable=r.reachable,
        authenticated=r.authenticated,
        status=r.status,
        resolved_rtsp_url=r.resolved_rtsp_url,
        width=r.width,
        height=r.height,
        fps=r.fps,
        codec=r.codec,
        onvif_supported=r.onvif_supported,
        ptz_supported=r.ptz_supported,
        manufacturer=r.manufacturer,
        model=r.model,
        error=r.error,
        notes=r.notes,
    )


def _apply_probe(db: Session, camera: Camera, r: ProbeResult) -> None:
    camera.status = CameraStatus(r.status)
    camera.resolved_rtsp_url = r.resolved_rtsp_url
    camera.width = r.width
    camera.height = r.height
    camera.fps = r.fps
    camera.codec = r.codec
    camera.onvif_supported = r.onvif_supported
    camera.ptz_supported = r.ptz_supported
    camera.night_vision = r.night_vision
    camera.manufacturer = r.manufacturer
    camera.model = r.model
    camera.last_probed_at = datetime.now(timezone.utc)
    camera.last_error = r.error

    # Refresh discovered streams.
    camera.streams.clear()
    for idx, s in enumerate(r.streams):
        camera.streams.append(
            CameraStream(
                profile_name=s.profile_name,
                rtsp_url=s.rtsp_url,
                width=s.width,
                height=s.height,
                fps=s.fps,
                codec=s.codec,
                is_primary=(idx == 0),
            )
        )
    db.flush()


def _probe_camera_task(camera_id: int) -> None:
    """Background re-probe with its own session (BackgroundTasks runs post-response)."""
    db = SessionLocal()
    try:
        cam = db.get(Camera, camera_id)
        if cam is None:
            return
        result = probe_camera(
            cam.ip_address, cam.port, cam.username, cam.password,
            cam.rtsp_path, cam.onvif_port,
        )
        _apply_probe(db, cam, result)
        db.commit()
    finally:
        db.close()


# ── routes ──────────────────────────────────────────────────────────────────
@router.post("/test-connection", response_model=ProbeOut)
def test_connection(
    payload: CameraCreate,
    _: User = Depends(require_role(Role.OPERATOR)),
) -> ProbeOut:
    """Probe a camera without persisting anything."""
    result = probe_camera(
        payload.ip_address, payload.port, payload.username, payload.password,
        payload.rtsp_path, payload.onvif_port,
    )
    return _result_to_probe_out(result)


@router.post("", response_model=CameraOut, status_code=status.HTTP_201_CREATED)
def create_camera(
    payload: CameraCreate,
    request: Request,
    background: BackgroundTasks,
    db: Session = Depends(get_db),
    user: User = Depends(require_role(Role.OPERATOR)),
) -> Camera:
    data = payload.model_dump()
    # Web/HLS sources have no IP to probe — give ip_address a placeholder and skip
    # the RTSP probe entirely; the scene pipeline resolves the stream at start.
    is_web = (data.get("source_type") or "rtsp").lower() != "rtsp"
    if is_web and not data.get("ip_address"):
        data["ip_address"] = "web"
    camera = Camera(**data)
    camera.status = CameraStatus.UNCONFIGURED
    db.add(camera)
    db.flush()
    audit.record(
        db, action="camera_created", user_id=user.id, resource="camera",
        resource_id=camera.id,
        ip_address=request.client.host if request.client else None,
        detail=f"ip={camera.ip_address}",
    )
    db.commit()
    db.refresh(camera)
    # Auto-probe in the background (zero-touch onboarding) — RTSP cameras only.
    if not is_web:
        background.add_task(_probe_camera_task, camera.id)
    return camera


@router.get("", response_model=list[CameraOut])
def list_cameras(
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> list[Camera]:
    return db.query(Camera).order_by(Camera.id).all()


@router.get("/{camera_id}", response_model=CameraOut)
def get_camera(
    camera_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> Camera:
    camera = db.get(Camera, camera_id)
    if camera is None:
        raise HTTPException(status_code=404, detail="Camera not found")
    return camera


@router.patch("/{camera_id}", response_model=CameraOut)
def update_camera(
    camera_id: int,
    payload: CameraUpdate,
    db: Session = Depends(get_db),
    _: User = Depends(require_role(Role.OPERATOR)),
) -> Camera:
    camera = db.get(Camera, camera_id)
    if camera is None:
        raise HTTPException(status_code=404, detail="Camera not found")
    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(camera, field, value)
    db.commit()
    db.refresh(camera)
    return camera


@router.delete("/{camera_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_camera(
    camera_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(require_role(Role.OPERATOR)),
) -> None:
    camera = db.get(Camera, camera_id)
    if camera is None:
        raise HTTPException(status_code=404, detail="Camera not found")
    db.delete(camera)
    audit.record(
        db, action="camera_deleted", user_id=user.id, resource="camera",
        resource_id=camera_id,
        ip_address=request.client.host if request.client else None,
    )
    db.commit()


@router.post("/{camera_id}/probe", response_model=CameraOut)
def reprobe_camera(
    camera_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_role(Role.OPERATOR)),
) -> Camera:
    """Synchronously re-probe a stored camera and persist the result."""
    camera = db.get(Camera, camera_id)
    if camera is None:
        raise HTTPException(status_code=404, detail="Camera not found")
    result = probe_camera(
        camera.ip_address, camera.port, camera.username, camera.password,
        camera.rtsp_path, camera.onvif_port,
    )
    _apply_probe(db, camera, result)
    db.commit()
    db.refresh(camera)
    return camera


@router.get("/{camera_id}/health", response_model=ProbeOut)
def camera_health(
    camera_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> ProbeOut:
    camera = db.get(Camera, camera_id)
    if camera is None:
        raise HTTPException(status_code=404, detail="Camera not found")
    if not camera.resolved_rtsp_url:
        raise HTTPException(status_code=409, detail="Camera not yet onboarded (no stream URL)")
    h = check_stream_health(camera.resolved_rtsp_url)
    return ProbeOut(
        reachable=h.online, authenticated=h.online,
        status="online" if h.online else "offline",
        width=h.width, height=h.height, fps=h.fps,
        error=None if h.online else h.detail,
        notes=[h.detail] if h.detail else [],
    )


@router.post("/{camera_id}/snapshot", status_code=status.HTTP_201_CREATED)
def take_snapshot(
    camera_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_role(Role.OPERATOR)),
) -> dict:
    camera = db.get(Camera, camera_id)
    if camera is None:
        raise HTTPException(status_code=404, detail="Camera not found")
    if not camera.resolved_rtsp_url:
        raise HTTPException(status_code=409, detail="Camera not yet onboarded (no stream URL)")

    ts = datetime.now(timezone.utc)
    token = ts.strftime("%Y%m%dT%H%M%S%f")
    result = capture_snapshot(camera.resolved_rtsp_url, camera.id, token)
    if result is None:
        raise HTTPException(status_code=502, detail="Could not capture frame from stream")

    snap = Snapshot(
        camera_id=camera.id,
        storage_key=result.storage_key,
        width=result.width,
        height=result.height,
        captured_at=ts,
    )
    db.add(snap)
    db.commit()
    db.refresh(snap)
    return {
        "id": snap.id,
        "storage_key": snap.storage_key,
        "url": f"/media/{snap.storage_key}",
        "width": snap.width,
        "height": snap.height,
    }
