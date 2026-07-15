"""Camera schemas."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models.camera import CameraStatus


class CameraCreate(BaseModel):
    """Everything onboarding needs — connection + placement only."""

    name: str = Field(min_length=1, max_length=120)
    ip_address: str | None = None          # required for rtsp; unused for web/hls sources
    port: int = 554
    username: str | None = None
    password: str | None = None
    rtsp_path: str | None = None
    onvif_port: int | None = 80

    # Scene module + stream source (default = the original parking/RTSP behaviour).
    scene_type: str = "parking"            # parking | livestock | …
    source_type: str = "rtsp"              # rtsp | hls | web
    stream_url: str | None = None          # .m3u8 or a web/YouTube page (for hls/web)

    location: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    direction: str | None = None
    lane: str | None = None
    role: str = "generic"             # entry_gate/exit_gate/parking_entry/parking_exit/generic
    barrier_controlled: bool = False
    inbound_motion: str | None = None   # up/down/left/right (entering direction on-screen)
    meters_per_pixel: float | None = None


class CameraUpdate(BaseModel):
    name: str | None = None
    username: str | None = None
    password: str | None = None
    rtsp_path: str | None = None
    onvif_port: int | None = None
    location: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    direction: str | None = None
    lane: str | None = None
    role: str | None = None
    barrier_controlled: bool | None = None
    inbound_motion: str | None = None
    meters_per_pixel: float | None = None
    scene_type: str | None = None
    source_type: str | None = None
    stream_url: str | None = None


class StreamOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    profile_name: str | None
    rtsp_url: str
    width: int | None
    height: int | None
    fps: float | None
    codec: str | None
    is_primary: bool


class CameraOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    ip_address: str
    port: int
    username: str | None
    rtsp_path: str | None
    onvif_port: int | None
    scene_type: str
    source_type: str
    stream_url: str | None
    location: str | None
    latitude: float | None
    longitude: float | None
    direction: str | None
    lane: str | None
    role: str
    barrier_controlled: bool
    inbound_motion: str | None
    meters_per_pixel: float | None
    status: CameraStatus
    width: int | None
    height: int | None
    fps: float | None
    codec: str | None
    onvif_supported: bool | None
    ptz_supported: bool | None
    night_vision: bool | None
    manufacturer: str | None
    model: str | None
    last_probed_at: datetime | None
    last_error: str | None
    created_at: datetime


class ProbeOut(BaseModel):
    """Result returned by test-connection / probe endpoints."""

    reachable: bool
    authenticated: bool
    status: str
    resolved_rtsp_url: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    codec: str | None = None
    onvif_supported: bool | None = None
    ptz_supported: bool | None = None
    manufacturer: str | None = None
    model: str | None = None
    error: str | None = None
    notes: list[str] = []
