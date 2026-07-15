"""Per-camera inference pipeline running in a background thread.

Loop: read frame -> sample every Nth -> detect+track -> publish events.
Designed for CPU: it never blocks the API, detection input is downscaled by the
model (imgsz), and the capture buffer is kept at 1 so we work on fresh frames
rather than a growing backlog (CPU inference is not real-time).
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from app.config import settings
from app.services.ai.detector import build_detector
from app.services.ai.detector.face import FaceDetector, face_detection_available
from app.services.ai.dwell import DwellTracker, plates_match
from app.services.ai.events import (
    TOPIC_ACTIVITY,
    TOPIC_DETECTION,
    TOPIC_FRAME,
    TOPIC_OBSERVATION,
    TOPIC_PRESENCE,
    TOPIC_RECOGNITION,
    TOPIC_TRACK_NEW,
    EventBus,
)
from app.services.ai.recognition import build_recognizers, run_recognizers
from app.services.ai.recognition.vehicle_class import classify_vehicle

logger = logging.getLogger(__name__)

_MAX_CONSECUTIVE_FAILURES = 30
_RECONNECT_BACKOFF_S = 3.0
# Plate OCR is retried as a vehicle moves, keeping the HIGHEST-confidence read
# (a well-framed frame reads far better than the first glimpse). ONNX plate OCR
# is light, so we can afford many cheap attempts. We stop early once a confident
# read is captured.
_MAX_PLATE_ATTEMPTS = 12
_PLATE_RETRY_EVERY_N = 2     # processed frames between attempts per track
_PLATE_GOOD_CONF = 0.85      # confident enough to stop retrying this track
_FRAME_PLATE_EVERY_N = 2     # processed frames between frame-level plate passes


_PREVIEW_MAX_WIDTH = 1280
_MOVE_THRESHOLD = 8.0  # px/s above which a non-human object counts as "moving"
_ACTIVITY_CONFIRM_FRAMES = 2  # consecutive frames before emitting an activity change
# BGR colours per coarse category for preview boxes.
_BOX_COLOR = {
    "vehicle": (0, 255, 0),
    "human": (255, 160, 0),
    "animal": (0, 165, 255),
    "object": (200, 200, 200),
    "face": (200, 90, 255),
}


def _fmt_dwell(seconds) -> str:
    if seconds is None:
        return ""
    s = int(round(seconds))
    return f"{s}s" if s < 60 else f"{s // 60}m{s % 60:02d}s"


def _label_for(obj, inf: dict) -> tuple[str, str]:
    """(title, subtitle) for an object's chip. Title = identity, subtitle = attributes —
    kept short so boxes stay uncluttered."""
    t = obj.object_type
    if t == "vehicle":
        plate = inf.get("plate")
        vtype = (inf.get("type") or obj.label or "Vehicle").title()
        title = plate or vtype
        make = " ".join(x for x in (inf.get("make"), inf.get("model")) if x)
        attr = " ".join(x for x in (inf.get("color"), make or (vtype if plate else "")) if x)
        act = inf.get("activity")
        if act in (None, "stopped"):                     # not moving → parked (long dwell) or stationary
            act = "parked" if (inf.get("dwell") or 0) >= 20 else "stationary"
        # ASCII separator only — OpenCV's Hershey font renders non-ASCII (e.g. "·") as "??".
        return title, " - ".join(x for x in (attr, act) if x)
    if t == "human":
        return "Person", (inf.get("activity") or "")
    if t == "animal":
        return (obj.label or "Animal").title(), (inf.get("color") or "")
    if t == "face":
        return "Face", ""
    return (obj.label or "Object").title(), (inf.get("color") or "")


def _annotate(frame, objects, info_by_track: dict) -> bytes | None:
    """Draw clean, uncluttered detection chips (identity + attributes + a dwell badge) over a
    semi-transparent panel per box, then JPEG-encode for the live preview."""
    try:
        import cv2
        import numpy as np

        img = frame.copy()
        fh, fw = img.shape[:2]
        u = fw / 1920.0                                   # UI scale relative to 1080p
        box_th = max(2, int(round(2.4 * u)))
        fs = max(0.5, 0.62 * u)                           # base font scale
        fs_sm = max(0.42, 0.5 * u)
        th = max(1, int(round(1.4 * u)))
        font = cv2.FONT_HERSHEY_DUPLEX
        pad = int(round(9 * u))

        def text_w(s, scale, t):
            (w, h), _ = cv2.getTextSize(s, font, scale, t)
            return w, h

        for obj in objects:
            x, y, w, h = (int(v) for v in obj.bbox)
            color = _BOX_COLOR.get(obj.object_type, (200, 200, 200))
            # Rounded-ish box: draw the rectangle + brighter corner ticks for a modern look.
            cv2.rectangle(img, (x, y), (x + w, y + h), color, box_th)
            cl = int(min(w, h) * 0.18)
            for (cx, cy, dx, dy) in [(x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)]:
                cv2.line(img, (cx, cy), (cx + dx * cl, cy), color, box_th + 1)
                cv2.line(img, (cx, cy), (cx, cy + dy * cl), color, box_th + 1)

            inf = info_by_track.get(obj.track_id, {}) if obj.track_id else {}
            title, subtitle = _label_for(obj, inf)
            dwell = _fmt_dwell(inf.get("dwell"))

            # Direction-of-travel arrow from the box centre for anything that's moving.
            vel = inf.get("vel")
            if vel:
                mag = (vel[0] ** 2 + vel[1] ** 2) ** 0.5
                if mag >= _MOVE_THRESHOLD:
                    ccx, ccy = x + w // 2, y + h // 2
                    ln = max(34 * u, min(90 * u, mag * 0.5))
                    ex, ey = int(ccx + vel[0] / mag * ln), int(ccy + vel[1] / mag * ln)
                    cv2.arrowedLine(img, (ccx, ccy), (ex, ey), (60, 220, 255), max(2, int(2.5 * u)), tipLength=0.35)

            (tw, tht) = text_w(title, fs, th)
            (dw, _dh) = text_w(dwell, fs_sm, th) if dwell else (0, 0)
            (sw, sht) = text_w(subtitle, fs_sm, th) if subtitle else (0, 0)
            gap = int(10 * u) if dwell else 0
            line1_w = tw + gap + dw
            chip_w = max(line1_w, sw) + pad * 2
            line_h = tht + int(6 * u)
            chip_h = pad + line_h + (line_h if subtitle else 0) + pad // 2

            # Place the chip above the box, or just inside the top if there's no room.
            cx0 = max(2, x)
            cy1 = y - chip_h - int(3 * u)
            if cy1 < 2:
                cy1 = y + int(3 * u)
            cx1 = min(cx0 + chip_w, fw - 2)

            # Semi-transparent dark panel (per-chip alpha blend — clean, readable).
            roi = img[max(0, cy1):cy1 + chip_h, cx0:cx1]
            if roi.size:
                dark = np.full_like(roi, (18, 18, 22))
                img[max(0, cy1):cy1 + chip_h, cx0:cx1] = cv2.addWeighted(roi, 0.35, dark, 0.65, 0)
            # Accent strip on the left edge of the chip.
            cv2.rectangle(img, (cx0, max(0, cy1)), (cx0 + max(2, int(3 * u)), cy1 + chip_h), color, -1)

            tx = cx0 + pad
            ty = max(0, cy1) + pad + tht
            cv2.putText(img, title, (tx, ty), font, fs, (255, 255, 255), th, cv2.LINE_AA)
            if dwell:
                cv2.putText(img, dwell, (tx + tw + gap, ty), font, fs_sm, (120, 235, 255), th, cv2.LINE_AA)
            if subtitle:
                cv2.putText(img, subtitle, (tx, ty + line_h), font, fs_sm, (200, 205, 215), th, cv2.LINE_AA)

        if fw > _PREVIEW_MAX_WIDTH:
            scale = _PREVIEW_MAX_WIDTH / fw
            img = cv2.resize(img, (_PREVIEW_MAX_WIDTH, int(fh * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return buf.tobytes() if ok else None
    except Exception:  # pragma: no cover - never break the pipeline over preview
        return None


def _activity_for(object_type: str, label: str, speed_px_s: float | None) -> str | None:
    """Readable activity from centroid pixel-speed, per object kind."""
    if speed_px_s is None:
        return None
    lbl = (label or "").lower()
    if object_type == "human":
        if speed_px_s >= settings.ai_human_run_threshold:
            return "running"
        if speed_px_s >= settings.ai_human_walk_threshold:
            return "walking"
        return "standing"
    moving = speed_px_s >= _MOVE_THRESHOLD
    if lbl in ("bicycle", "motorcycle"):
        return "riding" if moving else "stationary"
    if object_type == "vehicle":
        return "moving" if moving else "stopped"
    if object_type == "animal":
        return "moving" if moving else "still"
    return "moving" if moving else "still"


def _direction_word(vx: float, vy: float, min_speed: float) -> str | None:
    """Direction of travel from the (smoothed) velocity. In a camera scene, larger y (downward)
    reads as toward the camera, so vy>0 → approaching, vy<0 → moving away."""
    if (vx * vx + vy * vy) ** 0.5 < min_speed:
        return None
    if abs(vx) >= abs(vy):
        return "moving right" if vx > 0 else "moving left"
    return "approaching" if vy > 0 else "moving away"


@dataclass
class PipelineStats:
    camera_id: int
    status: str = "starting"          # starting/running/reconnecting/error/stopped
    model: str | None = None
    frames_read: int = 0
    frames_processed: int = 0
    last_detection_count: int = 0
    unique_tracks: int = 0
    processed_fps: float = 0.0
    last_error: str | None = None
    started_at: float = field(default_factory=time.time)

    def snapshot(self) -> dict:
        uptime = max(time.time() - self.started_at, 1e-6)
        return {
            "camera_id": self.camera_id,
            "status": self.status,
            "model": self.model,
            "frames_read": self.frames_read,
            "frames_processed": self.frames_processed,
            "last_detection_count": self.last_detection_count,
            "unique_tracks": self.unique_tracks,
            "processed_fps": round(self.processed_fps, 3),
            "uptime_seconds": round(uptime, 1),
            "last_error": self.last_error,
        }


class CameraPipeline(threading.Thread):
    def __init__(self, camera_id: int, rtsp_url: str, bus: EventBus,
                 scene=None, source_type: str = "rtsp", stream_url: str | None = None) -> None:
        super().__init__(name=f"pipeline-cam-{camera_id}", daemon=True)
        self.camera_id = camera_id
        self._rtsp_url = rtsp_url
        self._bus = bus
        # Scene module (parking by default) decides recognizers + domain metrics.
        from app.services.ai.scenes import get_scene
        self._scene = scene if scene is not None else get_scene(None)
        self._source_type = source_type
        self._stream_url = stream_url
        self._last_observe = 0.0                 # monotonic ts of last observation sample
        self._intrusion_labels: set[str] = set()  # currently-alerted intruders (debounce)
        # NB: must NOT be named ``_stop`` — that shadows Thread._stop(), which
        # join() calls internally (TypeError: 'Event' object is not callable).
        self._stop_event = threading.Event()
        self._seen_tracks: set[str] = set()
        # track_id -> (centroid_x, centroid_y, monotonic_time) for motion/activity
        self._track_motion: dict[str, tuple[float, float, float]] = {}
        self._sync_recognizers: list = []   # fast: colour, type, species (inline)
        self._async_recognizers: list = []  # slow: plate OCR (worker pool)
        # Plate-OCR retry bookkeeping per vehicle track.
        self._plate_found: set[str] = set()        # confident read captured
        self._plate_attempts: dict[str, int] = {}
        self._plate_last_frame: dict[str, int] = {}
        self._plate_enabled = False                 # frame-level plate pass active?
        self._frame_plate_last = -10 ** 9           # last frame_index a plate pass ran (throttle)
        self._plate_best_conf: dict[str, float] = {}  # best read so far per track
        self._plate_text: dict[str, str] = {}         # consensus plate text per track (canonical)
        self._plate_country: dict[str, str] = {}      # plate country per track
        # All plate reads per track (text, conf), capped — a plate is read many times
        # per vehicle, so per-position voting across reads cancels random OCR errors.
        self._plate_reads: dict[str, list[tuple[str, float]]] = {}
        # Canonical plate registry for this camera: OCR jitter (KCS66/KCS660/…) is
        # snapped to the highest-confidence variant so one vehicle reads as one
        # registration, not several. canon text -> best confidence seen.
        self._plate_canon: dict[str, float] = {}
        self._color_by_track: dict[str, str] = {}     # recognised colour per track
        self._vtype_by_track: dict[str, str] = {}     # vehicle body type per track
        self._trailer_by_track: dict[str, bool] = {}  # trailer present per track
        self._speed_max_by_track: dict[str, float] = {}  # peak px/s seen per track
        self._vel_by_track: dict[str, tuple[float, float]] = {}  # smoothed velocity (px/s) for direction
        # Fine-grained classification (make/model/year/body style), best-so-far.
        self._class_found: set[str] = set()           # confident identification captured
        self._class_best_conf: dict[str, float] = {}
        self._make_by_track: dict[str, str] = {}
        self._model_by_track: dict[str, str] = {}
        self._year_by_track: dict[str, int] = {}
        self._bodystyle_by_track: dict[str, str] = {}
        self._class_by_track: dict[str, str] = {}     # Government/Bus/Emergency/…
        # Which async recognizers are active (so retry loops stop appropriately).
        self._async_has_plate = False
        self._async_has_classifier = False
        self._activity_by_track: dict[str, str] = {}  # current activity per track
        self._activity_emitted: dict[str, str] = {}   # last activity we raised an event for
        self._activity_pending: dict[str, tuple[str, int]] = {}  # debounce buffer
        # Recognition (esp. plate OCR) runs off the capture thread so detection
        # and tracking stay responsive.
        self._recog_pool: ThreadPoolExecutor | None = None
        # Latest annotated JPEG for the live MJPEG preview (atomic bytes swap).
        self._latest_jpeg: bytes | None = None
        # Most recent detections, cached so the preview can be drawn on EVERY frame
        # (smooth video) while inference runs asynchronously every Nth frame.
        self._last_objects: list = []
        self._infer_pool: ThreadPoolExecutor | None = None
        self._infer_busy = False
        # Presence/dwell tracking (dedup the same object, accrue dwell time).
        self._dwell = DwellTracker(
            iou_match=settings.ai_presence_iou_match,
            expiry_s=settings.ai_presence_expiry_s,
            center_frac=settings.ai_presence_center_frac,
            require_continuity=settings.ai_presence_require_continuity,
            plate_max_dist=settings.ai_plate_fuzzy_max_dist,
        )
        self._presence_index: dict[int, int] = {}   # presence id -> per-type ordinal
        self._type_counts: dict[str, int] = {}       # object_type -> count assigned
        self._presence_snap: dict[int, str] = {}      # presence id -> snapshot media url
        self._presence_snapshot: dict = {"active": [], "counts": {}, "people_present": 0,
                                         "total_present": 0, "people_total": 0, "totals": {}}
        self.stats = PipelineStats(camera_id=camera_id)

    def presence_snapshot(self) -> dict:
        return self._presence_snapshot

    def latest_jpeg(self) -> bytes | None:
        return self._latest_jpeg

    def stop(self) -> None:
        self._stop_event.set()

    # ── main loop ────────────────────────────────────────────────────────────
    def run(self) -> None:
        import cv2

        try:
            # A scene may narrow the class vocabulary (only used by a YOLO-World
            # model; ignored for the default COCO detector, which already knows
            # cow/sheep/person/car/…).
            detector = build_detector(classes=self._scene.detector_classes())
        except Exception as exc:
            self.stats.status = "error"
            self.stats.last_error = str(exc)
            logger.error("Camera %s: detector init failed: %s", self.camera_id, exc)
            return
        self.stats.model = detector.model_name
        recognizers = self._scene.build_recognizers()
        logger.info("Camera %s: scene=%s recognizers=%s", self.camera_id,
                    self._scene.key, [r.name for r in recognizers])
        self._sync_recognizers = [r for r in recognizers if not r.is_async]
        # Plates are read FRAME-LEVEL (one pass over the whole frame), then each plate is assigned to
        # the vehicle whose box contains it — so an overlapping neighbour's plate can't be swallowed
        # by a per-vehicle crop and mis-assigned. So drop license_plate from the per-vehicle path.
        self._plate_enabled = any(r.name == "license_plate" for r in recognizers)
        self._async_recognizers = [r for r in recognizers if r.is_async and r.name != "license_plate"]
        self._async_has_plate = False   # plates no longer gate the per-vehicle retry loop
        self._async_has_classifier = any(
            r.name in ("vehicle_classifier", "vehicle_make_clip") for r in self._async_recognizers
        )
        # Warm up the CLIP make model off-thread so its first (slow) load doesn't stall plate OCR.
        for r in self._async_recognizers:
            if r.name == "vehicle_make_clip" and hasattr(r, "_lazy"):
                threading.Thread(target=r._lazy, daemon=True, name=f"clip-warm-{self.camera_id}").start()
        if self._async_recognizers or self._plate_enabled:
            # Single OCR worker: on CPU, more workers starve the detection/feed
            # thread for little plate-accuracy gain.
            self._recog_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix=f"recog-cam-{self.camera_id}"
            )

        # Face detection (YuNet) runs alongside object detection on the inference worker.
        self._face_detector = None
        if settings.ai_enable_face and face_detection_available():
            self._face_detector = FaceDetector(min_conf=settings.ai_face_min_conf)
            logger.info("Camera %s: face detection enabled (YuNet)", self.camera_id)

        sample_n = max(1, settings.frame_sample_every_n)
        cap = self._open(cv2)
        failures = 0
        frame_index = 0
        last_proc = [time.time()]   # boxed so the inference worker can update it

        # Detection/tracking runs on ONE background worker so the capture+display loop is never
        # blocked by CPU inference. The loop reads and shows every frame (smooth video at the
        # camera's fps); boxes refresh whenever an inference completes.
        self._infer_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"infer-cam-{self.camera_id}")

        def _infer(frame_in, idx):
            try:
                objects = detector.track(frame_in)
                if self._face_detector is not None:
                    objects = objects + self._face_detector.detect(frame_in)
                self._last_objects = objects
                self._dispatch(objects, frame_in, idx)
                self.stats.frames_processed += 1
                self.stats.last_detection_count = len(objects)
                now = time.time()
                dt = now - last_proc[0]
                if dt > 0:
                    inst = 1.0 / dt
                    self.stats.processed_fps = inst if self.stats.processed_fps == 0 else 0.7 * self.stats.processed_fps + 0.3 * inst
                last_proc[0] = now
            except Exception as exc:  # keep the pipeline alive on inference hiccups
                self.stats.last_error = str(exc)
                logger.exception("Camera %s: inference failed", self.camera_id)
            finally:
                self._infer_busy = False

        self.stats.status = "running"
        while not self._stop_event.is_set():
            if cap is None or not cap.isOpened():
                self.stats.status = "reconnecting"
                time.sleep(_RECONNECT_BACKOFF_S)
                cap = self._open(cv2)
                if cap is not None and cap.isOpened():
                    self.stats.status = "running"
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                failures += 1
                if failures >= _MAX_CONSECUTIVE_FAILURES:
                    cap.release()
                    cap = None
                    failures = 0
                continue
            failures = 0
            self.stats.frames_read += 1
            frame_index += 1

            # Submit inference on every Nth frame — but only when the worker is free, so a slow
            # inference just skips frames rather than piling up latency.
            if frame_index % sample_n == 0 and not self._infer_busy:
                self._infer_busy = True
                self._infer_pool.submit(_infer, frame.copy(), frame_index)

            # Draw the latest boxes on THIS frame and publish it — every frame, so the feed is smooth.
            self._latest_jpeg = _annotate(
                frame, self._last_objects, self._build_label_info()
            ) or self._latest_jpeg

        if cap is not None:
            cap.release()
        if self._infer_pool is not None:
            self._infer_pool.shutdown(wait=False, cancel_futures=True)
        if self._recog_pool is not None:
            self._recog_pool.shutdown(wait=False, cancel_futures=True)
        self.stats.status = "stopped"
        logger.info("Camera %s: pipeline stopped", self.camera_id)

    # ── helpers ──────────────────────────────────────────────────────────────
    def _resolve_url(self) -> str | None:
        """Current playable URL. For web/HLS sources this re-resolves each call
        (tokens expire); for RTSP it's just the stored URL."""
        from app.services.streaming import source as src
        if self._source_type and self._source_type.lower() != "rtsp":
            url = src.resolve(self._source_type, self._stream_url, self._rtsp_url)
            if url:
                self._rtsp_url = url
            return url
        return self._rtsp_url

    def _open(self, cv2):
        import os
        url = self._resolve_url()
        if not url:
            self.stats.last_error = f"Could not resolve {self._source_type} source"
            return None
        from app.services.streaming import source as src
        if src.is_hls(url):
            # HLS over HTTP: RTSP transport options don't apply; enable reconnects.
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "reconnect;1|reconnect_streamed;1|reconnect_delay_max;5")
        else:
            # Force TCP transport (+ generous socket timeout). Default FFmpeg RTSP is UDP, which drops
            # packets over the internet and produces macroblock corruption / choppy video — TCP delivers
            # a clean stream (this is why VLC, which uses TCP, looks fine). Set before opening the capture.
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000|max_delay;500000|reorder_queue_size;0"
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # pragma: no cover - backend dependent
            pass
        if not cap.isOpened():
            self.stats.last_error = f"Could not open stream ({self._source_type})"
            return None
        return cap

    def _dispatch(self, objects, frame, frame_index: int) -> None:
        now = time.time()
        for obj in objects:
            speed = self._update_motion(obj, now)
            attrs: dict = {}
            if speed is not None:
                attrs["speed_px_s"] = round(speed, 1)
                if obj.track_id:
                    self._speed_max_by_track[obj.track_id] = max(
                        self._speed_max_by_track.get(obj.track_id, 0.0), speed
                    )
            act = _activity_for(obj.object_type, obj.label, speed)
            # For a moving vehicle, replace the bare "moving" with its travel direction.
            if act == "moving" and obj.object_type == "vehicle" and obj.track_id:
                vel = self._vel_by_track.get(obj.track_id)
                if vel:
                    act = _direction_word(vel[0], vel[1], _MOVE_THRESHOLD) or act
            if act:
                attrs["activity"] = act
                if obj.track_id:
                    self._activity_by_track[obj.track_id] = act
                    self._maybe_emit_activity(obj, act)

            payload = {
                "camera_id": self.camera_id,
                "frame_index": frame_index,
                "object": {
                    "label": obj.label,
                    "object_type": obj.object_type,
                    "confidence": obj.confidence,
                    "bbox": list(obj.bbox),
                    "track_id": obj.track_id,
                    "attributes": attrs,
                },
            }
            self._bus.publish(TOPIC_DETECTION, payload)

            if obj.track_id and obj.track_id not in self._seen_tracks:
                self._seen_tracks.add(obj.track_id)
                self.stats.unique_tracks = len(self._seen_tracks)
                # Fast recognizers (colour/type/species) run inline so the
                # detection + its attributes persist immediately.
                if self._sync_recognizers:
                    crop = self._crop(frame, obj.bbox)
                    if crop is not None:
                        attrs.update(run_recognizers(self._sync_recognizers, crop, obj))
                if attrs.get("color"):
                    self._color_by_track[obj.track_id] = attrs["color"]
                if attrs.get("vehicle_type"):
                    self._vtype_by_track[obj.track_id] = attrs["vehicle_type"]
                if "has_trailer" in attrs:
                    self._trailer_by_track[obj.track_id] = attrs["has_trailer"]
                # Functional class from the detector/open-vocab label (plate-prefix
                # rules upgrade this later once a plate is read).
                if obj.object_type == "vehicle" and settings.ai_enable_vehicle_class:
                    cls = classify_vehicle(label=obj.label)
                    if cls:
                        attrs.update(cls)
                        self._class_by_track[obj.track_id] = cls["classification"]
                self._bus.publish(TOPIC_TRACK_NEW, payload)

            # Make/model (slow) retried across frames as it approaches. (Plates are frame-level.)
            self._maybe_enrich_async(obj, frame, frame_index)

        # Frame-level plate pass (throttled): read every plate in the whole frame once, then assign
        # each to the vehicle whose box contains it — so touching/overlapping boxes can't steal each
        # other's plate. Runs on the recog worker so it doesn't stall detection.
        if (self._plate_enabled and self._recog_pool
                and frame_index - self._frame_plate_last >= _FRAME_PLATE_EVERY_N):
            vehicles = [(o.track_id, float(o.bbox[0]), float(o.bbox[1]), float(o.bbox[2]), float(o.bbox[3]))
                        for o in objects if o.object_type == "vehicle" and o.track_id]
            if vehicles:
                self._frame_plate_last = frame_index
                self._recog_pool.submit(self._frame_plate_pass, frame.copy(), vehicles, frame_index)

        self._bus.publish(
            TOPIC_FRAME,
            {"camera_id": self.camera_id, "frame_index": frame_index, "count": len(objects)},
        )

        # Presence / dwell: dedup the same object and accrue dwell time. Pass the
        # per-track plate map so identity (not just position) governs matching —
        # a departed car's plate can't stick to whatever parks in its spot next.
        for kind, pr in self._dwell.update(objects, now, plate_of=self._plate_text):
            if kind == "arrived" and pr.pid not in self._presence_index:
                # Number per kind (label) so e.g. bicycles count 1,2,3 on their own.
                key = (pr.label or pr.object_type).lower()
                self._type_counts[key] = self._type_counts.get(key, 0) + 1
                self._presence_index[pr.pid] = self._type_counts[key]
            def _first(m):
                return next((m[t] for t in pr.track_ids if t in m), None)
            # Net on-screen displacement (for Entering/Exiting) and peak speed
            # (for km/h) accumulated over the presence's whole life.
            lcx = pr.last_bbox[0] + pr.last_bbox[2] / 2
            lcy = pr.last_bbox[1] + pr.last_bbox[3] / 2
            dx = lcx - pr.first_centroid[0]
            dy = lcy - pr.first_centroid[1]
            speed_px_s = max(
                (self._speed_max_by_track[t] for t in pr.track_ids
                 if t in self._speed_max_by_track),
                default=None,
            )
            # Capture a representative snapshot on arrival (cropped to the object);
            # reuse it for this presence's later events, drop it when it leaves. Gives
            # the downstream feed (e.g. NaturePaaS Live Events) an image per detection.
            if kind == "arrived":
                snap = self._capture_presence_snapshot(frame, pr, now)
                if snap:
                    self._presence_snap[pr.pid] = snap
            snapshot_url = self._presence_snap.get(pr.pid)
            if kind == "left":
                self._presence_snap.pop(pr.pid, None)
            self._bus.publish(TOPIC_PRESENCE, {
                "camera_id": self.camera_id, "kind": kind,
                "object_type": pr.object_type, "label": self._describe(pr),
                "dwell_seconds": pr.dwell(now), "moved": pr.moved,
                "presence_id": pr.pid, "entered_at": pr.first_seen,
                "snapshot_url": snapshot_url,
                "plate": pr.anchor_plate or _first(self._plate_text),
                "plate_country": _first(self._plate_country),
                "color": _first(self._color_by_track), "vehicle_type": _first(self._vtype_by_track),
                "has_trailer": _first(self._trailer_by_track),
                "make": _first(self._make_by_track), "model": _first(self._model_by_track),
                "year_estimate": _first(self._year_by_track),
                "body_style": _first(self._bodystyle_by_track),
                "classification": _first(self._class_by_track),
                "dx": dx, "dy": dy, "speed_px_s": speed_px_s,
            })
        self._presence_snapshot = self._build_presence_snapshot(now)

        # Scene-module domain metrics (headcount, occupancy…) + intrusion alerts.
        self._sample_observations(now)

        # Evaluate user-defined alert rules against the current presences.
        try:
            from app.services.ai.rules import get_rule_engine

            get_rule_engine().evaluate(self.camera_id, self._presence_snapshot, now)
        except Exception:  # pragma: no cover - rules must never break the pipeline
            logger.exception("Rule evaluation failed for camera %s", self.camera_id)

    def _sample_observations(self, now: float) -> None:
        """Emit the scene's domain metrics on a fixed interval, and raise an event
        the moment a new intruder appears (debounced by label)."""
        scene = self._scene
        metrics = scene.observe(self._presence_snapshot, now)
        if metrics and now - self._last_observe >= settings.ai_observation_interval_s:
            self._last_observe = now
            self._bus.publish(TOPIC_OBSERVATION, {
                "camera_id": self.camera_id, "scene_type": scene.key,
                "observed_at": now, "metrics": metrics,
            })
        # Intrusions: fire once per newly-present intruder set (don't spam per frame).
        intruders = scene.intrusions(self._presence_snapshot)
        labels = {i["label"] for i in intruders if i.get("label")}
        new = labels - self._intrusion_labels
        if new:
            self._bus.publish(TOPIC_OBSERVATION, {
                "camera_id": self.camera_id, "scene_type": scene.key,
                "observed_at": now, "intrusion": sorted(new),
            })
        self._intrusion_labels = labels

    def _capture_presence_snapshot(self, frame, pr, now: float) -> str | None:
        """Crop the object's bbox (padded) from the current frame, store a JPEG and
        return its /media URL. Best-effort — never breaks the pipeline.

        Storage policy (keeps a deployment from filling the disk): only object types in
        ``settings.snapshot_object_types`` (default: vehicles) get a stored image, and the
        write is skipped when free disk is low. Every object still produces events/counts;
        this only gates the saved file. Capture already happens once per presence (on
        arrival), so a lingering object is never re-photographed.
        """
        if pr.object_type not in settings.snapshot_object_type_set:
            return None
        try:
            import cv2
            import shutil

            from app.services.storage import get_storage

            # Disk guard — never let snapshots fill the disk (the OmniSight failure mode).
            root = settings.media_path
            root.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(root).free < settings.snapshot_min_free_mb * 1024 * 1024:
                logger.warning(
                    "Camera %s: snapshot skipped — under %d MB free",
                    self.camera_id, settings.snapshot_min_free_mb,
                )
                return None

            h, w = frame.shape[:2]
            bx, by, bw, bh = pr.last_bbox
            pad_x, pad_y = bw * 0.15, bh * 0.15
            x1, y1 = max(0, int(bx - pad_x)), max(0, int(by - pad_y))
            x2, y2 = min(w, int(bx + bw + pad_x)), min(h, int(by + bh + pad_y))
            crop = frame[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else frame
            # Cap width so a close-up vehicle can't produce an oversized JPEG.
            ch, cw = crop.shape[:2]
            if cw > settings.snapshot_max_width:
                scale = settings.snapshot_max_width / cw
                crop = cv2.resize(
                    crop, (settings.snapshot_max_width, max(1, int(ch * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                return None
            key = f"snapshots/cam_{self.camera_id}/{int(now * 1000)}_{pr.pid}.jpg"
            store = get_storage()
            store.save(key, buf.tobytes())
            return store.url_for(key)
        except Exception:  # pragma: no cover - snapshots must never break the pipeline
            logger.exception("Camera %s: snapshot capture failed", self.camera_id)
            return None

    def _build_label_info(self) -> dict:
        """Per-track display info for the live overlay: dwell (from presences) + recognised
        colour / type / make / model / plate / activity. Snapshots the maps read-safely."""
        now = time.time()
        dwell_by_track: dict = {}
        try:
            for pr in list(self._dwell.presences.values()):
                d = pr.dwell(now)
                for tid in pr.track_ids:
                    dwell_by_track[tid] = d
        except Exception:  # pragma: no cover - concurrent mutation; overlay is best-effort
            pass
        tids = (set(dwell_by_track) | set(self._color_by_track) | set(self._vtype_by_track)
                | set(self._plate_text) | set(self._make_by_track) | set(self._model_by_track)
                | set(self._activity_by_track))
        return {tid: {
            "dwell": dwell_by_track.get(tid),
            "color": self._color_by_track.get(tid),
            "type": self._vtype_by_track.get(tid),
            "make": self._make_by_track.get(tid),
            "model": self._model_by_track.get(tid),
            "plate": self._plate_text.get(tid),
            "activity": self._activity_by_track.get(tid),
            "vel": self._vel_by_track.get(tid),
        } for tid in tids}

    def _describe(self, pr) -> str:
        """Distinguishing label for a presence:
          vehicle -> 'White Car (KDX704C)'  (colour + plate, else #index)
          person  -> 'Person #2 (in blue)'  (stable index + clothing colour)
          object  -> 'Blue Ball #1'         (colour + label + index)
        """
        base = (pr.label or "object").title()
        idx = self._presence_index.get(pr.pid)
        color = next((self._color_by_track[t] for t in pr.track_ids
                      if t in self._color_by_track), None)
        # The locked anchor plate is this presence's identity; fall back to any
        # member track's read before it's locked.
        plate = pr.anchor_plate or next(
            (self._plate_text[t] for t in pr.track_ids if t in self._plate_text), None)

        if pr.object_type == "vehicle":
            # Prefer a recognised make/model ("White Toyota Land Cruiser") over the
            # coarse body label ("White Car") when the classifier has identified it.
            make = next((self._make_by_track[t] for t in pr.track_ids
                         if t in self._make_by_track), None)
            model = next((self._model_by_track[t] for t in pr.track_ids
                          if t in self._model_by_track), None)
            if make or model:
                name = " ".join(x for x in (color, make, model) if x)
            else:
                name = " ".join(x for x in (color, base) if x)
            if plate:
                return f"{name} ({plate})"
            return f"{name} #{idx}" if idx else name

        if pr.object_type == "human":
            name = f"Person #{idx}" if idx else "Person"
            return f"{name} (in {color.lower()})" if color else name

        # animal / generic object
        name = " ".join(x for x in (color, base) if x)
        return f"{name} #{idx}" if idx else name

    def _attr_for(self, pr, m: dict):
        """First value in per-track map ``m`` for any of a presence's track ids."""
        return next((m[t] for t in pr.track_ids if t in m), None)

    def _build_presence_snapshot(self, now: float) -> dict:
        items, by_type = [], {}
        for p in sorted(self._dwell.presences.values(), key=lambda x: x.first_seen):
            by_type[p.object_type] = by_type.get(p.object_type, 0) + 1
            item = {
                "id": p.pid, "object_type": p.object_type, "label": self._describe(p),
                "kind": p.label,  # raw detector label (e.g. 'cow') for scene modules
                "dwell_seconds": p.dwell(now), "moved": p.moved,
                "track_count": len(p.track_ids),
                "snapshot_url": self._presence_snap.get(p.pid),
            }
            if p.object_type == "vehicle":
                # Structured classification so the UI can show distinct fields
                # (the label already encodes them in text for events/alerts).
                item.update({
                    "color": self._attr_for(p, self._color_by_track),
                    "vehicle_type": self._attr_for(p, self._vtype_by_track),
                    "make": self._attr_for(p, self._make_by_track),
                    "model": self._attr_for(p, self._model_by_track),
                    "year_estimate": self._attr_for(p, self._year_by_track),
                    "body_style": self._attr_for(p, self._bodystyle_by_track),
                    "classification": self._attr_for(p, self._class_by_track),
                    "plate": p.anchor_plate or self._attr_for(p, self._plate_text),
                    "has_trailer": self._attr_for(p, self._trailer_by_track),
                })
            items.append(item)
        return {
            "active": items, "counts": by_type,
            "people_present": by_type.get("human", 0), "total_present": len(items),
            # Cumulative distinct objects seen this session (footfall), deduped
            # against tracker ID churn. _type_counts is keyed by label.
            "people_total": self._type_counts.get("person", 0),
            "totals": dict(self._type_counts),
        }

    def _maybe_enrich_async(self, obj, frame, frame_index: int) -> None:
        """Submit an async enrichment attempt (plate OCR + make/model/body-style)
        for a vehicle track, throttled and capped, retrying on later frames until
        BOTH a plate is read and the vehicle is confidently identified."""
        if not (self._async_recognizers and self._recog_pool):
            return
        tid = obj.track_id
        if obj.object_type != "vehicle" or not tid:
            return
        plate_done = (not self._async_has_plate) or (tid in self._plate_found)
        class_done = (not self._async_has_classifier) or (tid in self._class_found)
        if plate_done and class_done:
            return
        attempts = self._plate_attempts.get(tid, 0)
        if attempts >= _MAX_PLATE_ATTEMPTS:
            return
        last = self._plate_last_frame.get(tid)
        if last is not None and frame_index - last < _PLATE_RETRY_EVERY_N:
            return
        crop = self._crop(frame, obj.bbox)
        if crop is None:
            return
        self._plate_attempts[tid] = attempts + 1
        self._plate_last_frame[tid] = frame_index
        self._recog_pool.submit(self._recognize_async, tid, crop.copy(), obj)

    def _recognize_async(self, track_id: str, crop, obj) -> None:
        """Worker-thread task: run slow recognizers (plate OCR + classifier). Emit
        only the attributes that improve on the best read for the track so far,
        stopping each sub-task once it's confident."""
        try:
            attrs = run_recognizers(self._async_recognizers, crop, obj)
        except Exception:  # pragma: no cover
            logger.exception("Async recognition failed for camera %s", self.camera_id)
            return
        emit: dict = {}
        self._merge_plate(track_id, attrs, emit)
        self._merge_classification(track_id, attrs, emit)
        if emit:
            self._bus.publish(
                TOPIC_RECOGNITION,
                {"camera_id": self.camera_id, "track_id": track_id, "attributes": emit},
            )

    def _frame_plate_pass(self, frame, vehicles, frame_index: int) -> None:
        """Read plates from each vehicle's CROP (plates are tiny in the full 1080p frame, so a crop
        keeps them big enough to OCR), map each to frame coordinates, then assign it to the vehicle
        whose box CONTAINS the plate centre — smallest box wins on overlap. Crop sensitivity +
        containment assignment: reads every plate AND never hands it to a touching neighbour."""
        from app.services.ai.recognition.plate import read_frame_plates
        try:
            fh, fw = frame.shape[:2]
            # 1) Collect every plate box (in FRAME coordinates) from each vehicle crop.
            cands: list[dict] = []
            for (_tid, vx, vy, vw, vh) in vehicles:
                x0, y0 = max(0, int(vx)), max(0, int(vy))
                x1, y1 = min(fw, int(vx + vw)), min(fh, int(vy + vh))
                if x1 <= x0 or y1 <= y0:
                    continue
                for (px, py, pw, ph, text, conf, country) in read_frame_plates(frame[y0:y1, x0:x1]):
                    cands.append({"x": x0 + px, "y": y0 + py, "w": pw, "h": ph,
                                  "text": text, "conf": conf, "country": country})
            # 2) Dedupe: one physical plate is found in several overlapping crops. Keep the
            #    highest-confidence read among boxes that overlap AND agree on text, so a
            #    plate isn't processed (and assigned) once per neighbouring crop.
            deduped: list[dict] = []
            for c in sorted(cands, key=lambda d: d["conf"], reverse=True):
                if any(self._box_iou(c, d) >= 0.3
                       and plates_match(c["text"], d["text"], settings.ai_plate_fuzzy_max_dist)
                       for d in deduped):
                    continue
                deduped.append(c)
            # 3) Assign each plate to the vehicle it physically sits ON (not merely the
            #    smallest box whose edge clips it).
            for c in deduped:
                tid = self._assign_plate_to_vehicle(c, vehicles)
                if tid is None:
                    continue
                emit: dict = {}
                self._merge_plate(tid, {"plate_text": c["text"], "plate_confidence": c["conf"],
                                        "plate_country": c["country"]}, emit)
                if emit:
                    self._bus.publish(TOPIC_RECOGNITION,
                                      {"camera_id": self.camera_id, "track_id": tid, "attributes": emit})
        except Exception:  # pragma: no cover - never break the pipeline over plates
            logger.exception("Camera %s: frame plate pass failed", self.camera_id)

    @staticmethod
    def _box_iou(a: dict, b: dict) -> float:
        """IoU of two boxes given as {x, y, w, h} dicts."""
        ix = max(0.0, min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"]))
        iy = max(0.0, min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"]))
        inter = ix * iy
        union = a["w"] * a["h"] + b["w"] * b["h"] - inter
        return inter / union if union > 0 else 0.0

    def _assign_plate_to_vehicle(self, plate: dict, vehicles) -> str | None:
        """Pick the vehicle a plate belongs to. A plate belongs to the box that
        physically contains it — most of the plate's area inside — with ties broken
        toward where a plate actually is on a vehicle: low in the box and roughly
        horizontally centred. This beats "smallest containing box" for tightly-packed
        parking, where a neighbour's box can clip a plate's centre."""
        px, py, pw, ph = plate["x"], plate["y"], plate["w"], plate["h"]
        parea = (pw * ph) or 1.0
        pcx = px + pw / 2.0
        best_tid, best_score = None, 0.0
        for (tid, vx, vy, vw, vh) in vehicles:
            ix = max(0.0, min(px + pw, vx + vw) - max(px, vx))
            iy = max(0.0, min(py + ph, vy + vh) - max(py, vy))
            contain = (ix * iy) / parea            # fraction of the plate inside this vehicle
            if contain < settings.ai_plate_assign_min_containment:
                continue
            low = max(0.0, min(1.0, ((py + ph / 2.0) - vy) / (vh or 1.0)))   # 0 top … 1 bottom
            centred = 1.0 - min(1.0, abs(pcx - (vx + vw / 2.0)) / ((vw / 2.0) or 1.0))
            area_pref = 1.0 / ((vw * vh) or 1.0)   # negligible final tiebreak → tighter box
            score = contain * 3.0 + low * 1.5 + centred * 0.5 + area_pref * 1e-6
            if score > best_score:
                best_score, best_tid = score, tid
        return best_tid

    def _canonical_plate(self, text: str, conf: float) -> str:
        """Collapse OCR jitter to one spelling per vehicle. If ``text`` is within the
        fuzzy edit distance of a plate already seen on this camera, return that
        canonical spelling — promoting ``text`` to canonical only when it's read more
        confidently. Keeps one car from registering as KCS66/KCS660/KCS662/…"""
        text = text.upper()
        max_dist = settings.ai_plate_fuzzy_max_dist
        match = next((c for c in self._plate_canon if plates_match(text, c, max_dist)), None)
        if match is None:
            self._plate_canon[text] = conf
            return text
        if conf > self._plate_canon[match] and text != match:
            # A more confident spelling wins — re-point the registry and any tracks
            # already labelled with the old spelling.
            del self._plate_canon[match]
            self._plate_canon[text] = conf
            for t, p in self._plate_text.items():
                if p == match:
                    self._plate_text[t] = text
            for pr in self._dwell.presences.values():
                if pr.anchor_plate == match:
                    pr.anchor_plate = text
            return text
        self._plate_canon[match] = max(self._plate_canon[match], conf)
        return match

    @staticmethod
    def _plate_consensus(reads: list[tuple[str, float]]) -> tuple[str, float]:
        """Vote a plate from many reads. Picks the length with the most confidence,
        then per position the character with the highest summed confidence — so a
        random per-frame misread is outvoted by the frames that got it right. Returns
        (text, agreement 0..1). Country-agnostic: imposes no format."""
        from collections import defaultdict
        wlen: dict[int, float] = defaultdict(float)
        for t, c in reads:
            wlen[len(t)] += c
        target = max(wlen, key=wlen.get)
        sel = [(t, c) for t, c in reads if len(t) == target]
        chars, agree = [], 0.0
        for i in range(target):
            votes: dict[str, float] = defaultdict(float)
            for t, c in sel:
                votes[t[i]] += c
            total = sum(votes.values()) or 1.0
            ch = max(votes, key=votes.get)
            chars.append(ch)
            agree += votes[ch] / total
        return "".join(chars), (agree / target if target else 0.0)

    def _merge_plate(self, track_id: str, attrs: dict, emit: dict) -> None:
        """Fold a plate read into the track's running consensus, then correct it against
        the (known) country's format. Emits only when the resolved spelling changes, so
        the read converges to one stable, character-accurate plate."""
        from app.services.ai.recognition.plate import _guess_country, correct_plate_text

        text = attrs.get("plate_text")
        if not text:
            return
        conf = float(attrs.get("plate_confidence") or 0.0)
        # Accumulate every read (capped) — voting needs the whole sample, not just the best.
        reads = self._plate_reads.setdefault(track_id, [])
        reads.append((text.upper(), conf))
        if len(reads) > 60:
            del reads[0]
        self._plate_best_conf[track_id] = max(self._plate_best_conf.get(track_id, 0.0), conf)

        # Consensus across reads → country-aware class correction → canonical spelling.
        voted, agreement = self._plate_consensus(reads)
        # Country from the CONSENSUS (authoritative), not a single raw read whose first
        # char may be misread; fall back to the read's own guess.
        country = _guess_country(voted) or attrs.get("plate_country")
        corrected = correct_plate_text(voted, country)
        final = self._canonical_plate(corrected, agreement)

        if agreement >= 0.5 and self._plate_best_conf[track_id] >= _PLATE_GOOD_CONF:
            self._plate_found.add(track_id)  # stable + confident; stop retrying
        if country:
            self._plate_country[track_id] = country

        prev = self._plate_text.get(track_id)
        self._plate_text[track_id] = final
        if final == prev:
            return  # no spelling change — don't re-announce
        emit["plate_text"] = final
        emit["plate_confidence"] = round(agreement, 3)
        if country:
            emit["plate_country"] = country
        # Plate-prefix rules are the highest-trust class signal — upgrade here
        # (e.g. a 'GK' plate makes this a Government vehicle regardless of body).
        if settings.ai_enable_vehicle_class:
            cls = classify_vehicle(plate_text=final)
            if cls:
                self._class_by_track[track_id] = cls["classification"]
                emit.update(cls)

    def _merge_classification(self, track_id: str, attrs: dict, emit: dict) -> None:
        """Keep the highest-confidence make/model/body-style; add to ``emit``."""
        if not (attrs.get("make") or attrs.get("model") or attrs.get("body_style")):
            return
        conf = float(attrs.get("model_confidence") or attrs.get("make_confidence")
                     or attrs.get("body_style_confidence") or 0.0)
        if conf <= self._class_best_conf.get(track_id, 0.0):
            return
        self._class_best_conf[track_id] = conf
        if attrs.get("make"):
            self._make_by_track[track_id] = attrs["make"]
        if attrs.get("model"):
            self._model_by_track[track_id] = attrs["model"]
        if attrs.get("year_estimate"):
            self._year_by_track[track_id] = attrs["year_estimate"]
        if attrs.get("body_style"):
            self._bodystyle_by_track[track_id] = attrs["body_style"]
        if conf >= settings.ai_classifier_good_conf:
            self._class_found.add(track_id)  # identified; stop re-classifying
        for k in ("make", "model", "year_estimate", "model_confidence",
                  "body_style", "body_style_confidence"):
            if k in attrs:
                emit[k] = attrs[k]

    def _maybe_emit_activity(self, obj, act: str) -> None:
        """Emit an event when a track's activity changes (debounced over a few
        frames to avoid flicker near the moving/stopped boundary)."""
        tid = obj.track_id
        if act == self._activity_emitted.get(tid):
            self._activity_pending.pop(tid, None)
            return
        cand, count = self._activity_pending.get(tid, (None, 0))
        count = count + 1 if cand == act else 1
        self._activity_pending[tid] = (act, count)
        if count < _ACTIVITY_CONFIRM_FRAMES:
            return
        self._activity_emitted[tid] = act
        self._activity_pending.pop(tid, None)
        pr = self._presence_for_track(tid)
        label = self._describe(pr) if pr is not None else obj.label.title()
        self._bus.publish(TOPIC_ACTIVITY, {
            "camera_id": self.camera_id,
            "track_id": tid,
            "object_type": obj.object_type,
            "label": label,  # presence identity (e.g. "Person #3 (in blue)")
            "activity": act,
        })

    def _presence_for_track(self, tid: str):
        for p in self._dwell.presences.values():
            if tid in p.track_ids:
                return p
        return None

    def _update_motion(self, obj, now: float) -> float | None:
        """Update per-track centroid history; return pixel speed (px/s) or None."""
        if not obj.track_id:
            return None
        x, y, w, h = obj.bbox
        cx, cy = x + w / 2, y + h / 2
        prev = self._track_motion.get(obj.track_id)
        self._track_motion[obj.track_id] = (cx, cy, now)
        if prev is None:
            return None
        px, py, pt = prev
        dt = now - pt
        if dt <= 0:
            return None
        vx, vy = (cx - px) / dt, (cy - py) / dt
        pv = self._vel_by_track.get(obj.track_id)
        # EMA-smooth the velocity so the direction doesn't flicker frame-to-frame.
        self._vel_by_track[obj.track_id] = (vx, vy) if pv is None else (0.6 * pv[0] + 0.4 * vx, 0.6 * pv[1] + 0.4 * vy)
        return (vx * vx + vy * vy) ** 0.5

    @staticmethod
    def _crop(frame, bbox):
        x, y, w, h = (int(v) for v in bbox)
        fh, fw = frame.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(fw, x + w), min(fh, y + h)
        if x1 <= x0 or y1 <= y0:
            return None
        return frame[y0:y1, x0:x1]
