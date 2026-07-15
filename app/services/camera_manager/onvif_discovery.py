"""ONVIF interrogation: device info, media profiles, PTZ capability.

Uses ``onvif-zeep`` if installed. Every entry point degrades gracefully to an
"ONVIF unavailable" result so the platform still works with plain RTSP cameras
or when the dependency is not installed (e.g. minimal CPU dev box).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class OnvifInfo:
    supported: bool = False
    manufacturer: str | None = None
    model: str | None = None
    ptz_supported: bool | None = None
    stream_uris: list[str] = field(default_factory=list)
    error: str | None = None


def query_onvif(
    ip: str,
    port: int,
    username: str | None,
    password: str | None,
) -> OnvifInfo:
    """Connect to an ONVIF device and return device info + RTSP stream URIs."""
    try:
        from onvif import ONVIFCamera  # type: ignore
    except ImportError:
        return OnvifInfo(supported=False, error="onvif-zeep not installed")

    try:
        cam = ONVIFCamera(ip, port, username or "", password or "")
        info = cam.devicemgmt.GetDeviceInformation()
        result = OnvifInfo(
            supported=True,
            manufacturer=getattr(info, "Manufacturer", None),
            model=getattr(info, "Model", None),
        )

        # PTZ capability
        try:
            caps = cam.devicemgmt.GetCapabilities({"Category": "All"})
            result.ptz_supported = bool(getattr(caps, "PTZ", None))
        except Exception:  # pragma: no cover
            result.ptz_supported = None

        # Media profiles -> RTSP stream URIs
        try:
            media = cam.create_media_service()
            for profile in media.GetProfiles():
                req = media.create_type("GetStreamUri")
                req.ProfileToken = profile.token
                req.StreamSetup = {
                    "Stream": "RTP-Unicast",
                    "Transport": {"Protocol": "RTSP"},
                }
                uri = media.GetStreamUri(req)
                if getattr(uri, "Uri", None):
                    result.stream_uris.append(uri.Uri)
        except Exception as exc:  # pragma: no cover
            logger.debug("ONVIF media profile query failed for %s: %s", ip, exc)

        return result
    except Exception as exc:  # pragma: no cover - network/credential dependent
        msg = str(exc)
        logger.debug("ONVIF query failed for %s:%s — %s", ip, port, msg)
        return OnvifInfo(supported=False, error=msg)


def discover_devices(timeout_s: int = 4) -> list[str]:
    """WS-Discovery scan of the local network; returns candidate IP addresses."""
    try:
        from wsdiscovery.discovery import ThreadedWSDiscovery  # type: ignore
    except ImportError:
        logger.info("WSDiscovery not installed; network discovery disabled.")
        return []

    ips: set[str] = set()
    wsd = ThreadedWSDiscovery()
    try:
        wsd.start()
        services = wsd.searchServices(timeout=timeout_s)
        for svc in services:
            for xaddr in svc.getXAddrs():
                # xaddr looks like http://192.168.1.64/onvif/device_service
                host = xaddr.split("//", 1)[-1].split("/", 1)[0].split(":")[0]
                if host:
                    ips.add(host)
    except Exception as exc:  # pragma: no cover
        logger.debug("WS-Discovery failed: %s", exc)
    finally:
        try:
            wsd.stop()
        except Exception:  # pragma: no cover
            pass
    return sorted(ips)
