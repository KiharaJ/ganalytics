"""Application configuration loaded from environment / .env file."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Central settings. Env vars are prefixed with ``AVAP_``."""

    model_config = SettingsConfigDict(
        env_prefix="AVAP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # General
    env: str = "development"
    secret_key: str = "dev-insecure-secret-change-me"
    access_token_expire_minutes: int = 720
    jwt_algorithm: str = "HS256"

    # Database
    database_url: str = "sqlite:///./data/avap.db"

    # Media storage
    storage_backend: str = "local"
    media_root: str = "./media"
    # Snapshot storage policy — keeps a long-running deployment from filling the disk
    # (the failure mode that took the shared droplet to 100%). Events/counts are still
    # recorded for every object; these settings only gate the *stored image*.
    #   snapshot_object_types: comma-separated allowlist (vehicle,human,animal,object).
    #     Default 'vehicle' — only vehicles get a saved snapshot.
    snapshot_object_types: str = "vehicle"
    snapshot_max_width: int = 640           # cap a close-up crop's width (px) before JPEG encode
    snapshot_retention_hours: int = 24      # background sweep deletes snapshots older than this (0 = keep forever)
    snapshot_sweep_interval_minutes: int = 60
    snapshot_min_free_mb: int = 500         # disk guard: skip saving when free space is below this

    # Bootstrap admin (created on first run if no users exist)
    bootstrap_admin_email: str = "admin@avap.local"
    bootstrap_admin_password: str = "changeme"

    # Streaming / probing
    probe_timeout_seconds: int = 10
    frame_sample_every_n: int = 5

    # ── AI pipeline (Phase 2) ────────────────────────────────────────────────
    # Detection model. yolo11m = best accuracy that stays responsive on CPU (~0.35s/frame, detects
    # more than 11s). AVAP_AI_MODEL=yolo11n.pt for max speed; =yolo11x.pt for best-possible accuracy
    # on a GPU host (too slow on CPU — boxes would lag several seconds).
    ai_model: str = "yolo11m.pt"
    ai_confidence: float = 0.30
    # 'auto' resolves to CUDA > MPS (Apple Silicon) > CPU. Force with 'cpu'/'cuda'/'0'/'mps'.
    ai_device: str = "auto"
    ai_tracker: str = "bytetrack.yaml"  # ByteTrack via Ultralytics
    # Open-vocabulary detection (YOLO-World): detect arbitrary classes by name.
    ai_world_model: str = "yolov8s-worldv2.pt"
    ai_world_classes: str = "person,car,truck,bus,motorcycle,bicycle,kick scooter,ball,chair,dog,backpack,handbag"
    ai_imgsz: int = 640                 # model input size (frames downscaled to this)
    # Persist a Detection row for ongoing tracks every N frames (carries the
    # current activity/speed into history). 0 = appearance only.
    ai_persist_every_n_frames: int = 30

    # ── Phase 3: specialized recognition ─────────────────────────────────────
    ai_enable_recognition: bool = True   # master switch for the recognition stage
    ai_enable_color: bool = True         # vehicle colour (OpenCV, no model)
    # Trailer detection via bbox geometry (no model). A towed unit makes the
    # vehicle box far wider than tall; flag only above this width:height ratio.
    ai_enable_trailer: bool = True
    ai_trailer_aspect_ratio: float = 2.6
    # Minimum on-screen displacement (px) before a pass is labelled Entering/Exiting.
    ai_direction_min_px: float = 20.0
    # ── Presence / dwell tracking ───────────────────────────────────────────
    # A presence expires this many seconds after it stops being matched.
    ai_presence_expiry_s: float = 20.0
    # Min box IoU to treat a detection as the same presence across tracker ID churn.
    ai_presence_iou_match: float = 0.2
    # Centroid-proximity match radius, as a fraction of the box diagonal (survives
    # small jitter without a plate; a bay takeover is caught by plate identity below).
    ai_presence_center_frac: float = 0.6
    # Sustaining a presence needs identity continuity, not just a body in the same
    # spot: a detection may only join by loose centroid proximity (no real box
    # overlap) when its plate is compatible with — or not yet contradicting — the
    # presence's. This stops a parking bay's presence being kept alive forever by a
    # succession of different cars.
    ai_presence_require_continuity: bool = True
    # Seconds between scene-module metric samples (livestock headcount, occupancy…).
    ai_observation_interval_s: float = 30.0
    # Max Levenshtein distance at which two plate reads count as the SAME vehicle
    # (absorbs OCR jitter, e.g. KCS66 ↔ KCS660). A read farther than this in an
    # occupied spot is a DIFFERENT vehicle → the stale presence is retired, so a
    # departed car's plate stops "sticking" to whatever parks there next.
    ai_plate_fuzzy_max_dist: int = 1
    # Minimum fraction of a plate's box that must fall inside a vehicle's box for
    # that vehicle to own the plate. Stops a neighbour's box (in tightly-packed
    # parking) from claiming a plate that merely clips its edge.
    ai_plate_assign_min_containment: float = 0.6
    ai_enable_plate_ocr: bool = True     # license-plate OCR (needs easyocr)
    ai_plate_ocr_langs: str = "en"       # comma-separated EasyOCR language codes
    # Optional YOLO license-plate detector weights (.pt). If set and present,
    # used as the plate localizer ahead of the classical-CV fallback.
    ai_plate_model: str | None = None
    # Purpose-built ANPR models (open-image-models + fast-plate-ocr, ONNX/CPU).
    # Used automatically when those packages are installed.
    ai_plate_detector_model: str = "yolo-v9-t-384-license-plate-end2end"
    ai_plate_ocr_model: str = "cct-xs-v2-global-model"
    # Fine-tuned plate-OCR model (fast-plate-ocr): point these at a locally trained
    # ONNX + its plate-config YAML and they REPLACE the hub model above. Both must be
    # set and exist; otherwise the hub model is used (a warning is logged if a path was
    # given but not found). This is the drop-in path for reading hard local plates.
    ai_plate_ocr_model_path: str | None = None    # path to fine-tuned OCR .onnx
    ai_plate_ocr_config_path: str | None = None   # path to its fast-plate-ocr config .yaml
    # Pixel-displacement-per-second thresholds for human activity estimation.
    ai_human_walk_threshold: float = 12.0
    ai_human_run_threshold: float = 60.0

    # ── Phase B: fine-grained vehicle classification (ONNX, CPU, optional) ────
    # Make/model/year and body style activate only when a model + labels file are
    # configured and present; otherwise they stay dormant (nothing fabricated).
    ai_enable_makemodel: bool = True
    ai_makemodel_model: str | None = None    # path to the make/model .onnx
    ai_makemodel_labels: str | None = None   # labels file ("Make|Model|Year" per index)
    ai_makemodel_input: int = 224            # square input size the model expects
    ai_enable_body_style: bool = True
    ai_body_style_model: str | None = None   # path to the body-style .onnx
    ai_body_style_labels: str | None = None  # labels file (SUV/Sedan/Pickup/Van/…)
    ai_body_style_input: int = 224
    # Brand / make-from-logo classifier — fills `make` from the badge + grille when
    # the fine make/model net is unconfident (brands are market-agnostic).
    ai_enable_brand: bool = True
    ai_brand_model: str | None = None        # path to the brand .onnx
    ai_brand_labels: str | None = None       # labels file (Toyota/Honda/Nissan/…)
    ai_brand_input: int = 224
    # Brand is a 49-way task, so its peak confidence is naturally lower — gate on
    # the top-1/top-2 MARGIN instead of a flat threshold: accept when top-1 ≥
    # min_conf AND top-1 ≥ margin × top-2.
    ai_brand_min_conf: float = 0.35
    ai_brand_margin: float = 2.0
    # Vehicle class aggregation (Government/Diplomatic/Bus/Emergency/… — rules, no
    # model). Folds plate prefix + detector label + branding into a classification.
    ai_enable_vehicle_class: bool = True
    # CLIP zero-shot vehicle MAKE (Toyota/Mazda/Land Rover…) — brand-level, no trained model needed
    # (uses open-clip-torch). A fine-tuned ONNX via AVAP_AI_MAKEMODEL_MODEL gives exact models.
    # OFF by default: CLIP zero-shot is confidently-wrong on distant CCTV (Land Rover→"Isuzu"). Turn
    # on (AVAP_AI_ENABLE_MAKE_CLIP=1) only as a rough best-effort; reliable make/model needs a
    # fine-tuned ONNX via AVAP_AI_MAKEMODEL_MODEL.
    ai_enable_make_clip: bool = False
    ai_make_clip_min_conf: float = 0.45
    # Face detection (OpenCV YuNet, weights/face_detection_yunet_2023mar.onnx) with dwell.
    ai_enable_face: bool = True
    ai_face_min_conf: float = 0.6
    # Minimum top-1 confidence to accept a classification, and the level above
    # which a track is "identified" and stops being re-classified on later frames.
    ai_classifier_min_conf: float = 0.45
    ai_classifier_good_conf: float = 0.80

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def media_path(self) -> Path:
        p = Path(self.media_root)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def snapshot_object_type_set(self) -> set[str]:
        """Object types (vehicle/human/animal/object) that get a stored snapshot."""
        return {t.strip().lower() for t in self.snapshot_object_types.split(",") if t.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
