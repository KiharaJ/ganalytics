# ganalytics — Multi-Vertical Analytics (exploration fork of GVision)

> **This is the analytics-exploration project**, forked from GVision on 2026-07-15.
> The stable **parking / NaturePaaS** product lives in the sibling `../gvision` and
> stays parking-only. This fork is where we explore **all other verticals** —
> livestock/barn, salon, carwash, … — on the generic `SceneModule` + `Observation`
> engine. It runs independently: **local SQLite DB** and **port 8078** (gvision owns
> :8077 and the production MySQL). See `deploy/run-ganalytics.sh`.

---

# GVision — Gnovation Vision Analytics Platform

Turn any ONVIF/RTSP camera into a smart sensor. A user enters a camera IP +
credentials, clicks **Start Analysis**, and GVision detects, tracks, classifies and
analyses everything in the camera's field of view. It is a detection **engine** —
other systems (e.g. NaturePaaS gate ticketing) consume its data via the Integration API.

> Note: the configuration env-var prefix remains `AVAP_` and the bootstrap login
> `admin@avap.local` for backwards compatibility; only the product branding changed.

The engine is **generic** — the same core runs at a conservation gate (lions,
zebras, tour vehicles), an airport (baggage, queues), or a highway (trucks,
speeding). Only the *rules* change.

> **Status: Phases 1–4 complete and runnable.**
> Phase 1 = core infrastructure. Phase 2 = the AI pipeline (detection,
> tracking, event bus, persistence). Phase 3 = specialized recognition
> (colour, plate OCR, species, body type, behaviour) + a live annotated
> MJPEG preview. Phase 4 = analytics (traffic stats, trends, heatmaps,
> historical search). Phase 5+ plugs into the same schema/bus.

---

## What's in Phase 1

| Area | Delivered |
|------|-----------|
| **Camera onboarding** | Zero-touch probe: TCP reachability → ONVIF interrogation (device info, PTZ, stream URIs) → RTSP candidate building (explicit path → ONVIF URIs → vendor templates) → OpenCV probe for resolution/FPS/codec. WS-Discovery network scan. |
| **Stream services** | Health checks, snapshot capture, bounded short-clip recording. |
| **Database schema** | Full schema from the spec: cameras, streams, detections, vehicles, vehicle passes, plates, animals, humans, objects, events, alerts, snapshots, videos, system logs, users, audit logs. |
| **Storage** | Pluggable backend abstraction (local disk now; S3/GCS later is one class). |
| **Auth & security** | JWT login, bcrypt password hashing, role-based access control (viewer → analyst → operator → admin), append-only audit log. |
| **Dashboard** | Server-rendered skeleton: login, system health, camera list, onboard-a-camera form with live "Test connection". |
| **API** | REST + OpenAPI docs at `/docs`. |

### Phase 2 — AI pipeline

| Area | Delivered |
|------|-----------|
| **Frame extraction** | Per-camera background thread reads RTSP, samples every Nth frame, buffer kept at 1 for freshness, auto-reconnects. |
| **Detection** | Ultralytics YOLO11 (default `yolo11n.pt`, CPU). Pluggable `Detector` interface — swap for RT-DETR/Grounding DINO without touching the pipeline. |
| **Tracking** | ByteTrack via Ultralytics; one tracker per camera so IDs never cross streams. |
| **Taxonomy** | Model class labels folded into vehicle / human / animal / object (wildlife labels included for Phase 3). |
| **Event bus** | In-process pub/sub (`detection`, `track_new`, `frame_processed`); same shape as a future Redis/MQTT bus. |
| **Persistence** | New tracks → `Detection` row + semantic `Event` ("Vehicle Arrived", "Animal Detected", …). Optional every-N-frame persistence. |
| **Control API** | `POST /api/cameras/{id}/analysis/start` · `/stop` · `GET /analysis/status` · `GET /cameras/{id}/detections`. Dashboard has Start/Stop buttons + a live event feed. |

Install the AI deps (heavy, lazily imported — the app runs without them):

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install ultralytics
```

Then onboard a camera, click **Start analysis**, and detections/events stream
into the dashboard. On CPU this is near-real-time at a reduced frame rate
(tune `AVAP_FRAME_SAMPLE_EVERY_N`); use a GPU for full-rate multi-stream.

### Phase 3 — specialized recognition

| Recognizer | Backend | Notes |
|------------|---------|-------|
| **Vehicle colour** | OpenCV HSV bucketing | No model download. Maps to White/Silver/Black/Grey/Blue/Green/Yellow/Red/Orange/Brown/… |
| **License plate ANPR** | open-image-models (YOLO-v9 plate detector) + fast-plate-ocr (ONNX, CPU) | Two-stage: localize the plate, then OCR the tight crop. Retries across frames and **keeps the highest-confidence read** per vehicle. Falls back to a classical-CV localizer + EasyOCR if those packages are absent. Light Kenya/TZ/UG/RW country heuristic. |
| **Vehicle body type** | label mapping | Car/Truck/Bus/Motorcycle/… |
| **Animal species** | label mapping | Hook for a fine-tuned wildlife classifier (lion, leopard, …). |
| **Human behaviour** | track-motion | walking/running/standing estimate from centroid speed. |
| **Make/model · scene segmentation** | plug-in interface | Wired but stubbed — supply a CompCars-style classifier / SAM2 weights. |

Recognition runs **off the capture thread** (a worker pool) on each track's
first appearance, so OCR latency never stalls detection/tracking. Results land
in `vehicles`, `license_plates`, `animals`, `humans` and enrich event summaries
("Vehicle Arrived: White Car (KDG234M)"). Read them at `GET /api/vehicles`,
`/api/license-plates`, `/api/animals`, `/api/humans`.

Install ANPR (optional — auto-downloads small ONNX weights on first use):

```powershell
.\.venv\Scripts\python.exe -m pip install open-image-models fast-plate-ocr onnxruntime
# fallback OCR if you skip fast-plate-ocr:
.\.venv\Scripts\python.exe -m pip install easyocr
```

Plate models are swappable via env (the architecture is model-agnostic):

```
AVAP_PLATE_DETECTOR_MODEL=yolo-v9-t-384-license-plate-end2end   # open-image-models
AVAP_PLATE_OCR_MODEL=cct-xs-v2-global-model                     # fast-plate-ocr
AVAP_PLATE_MODEL=path\to\custom-yolo-plate.pt                   # optional .pt detector
```

> **Accuracy note:** ANPR quality is dominated by the *shot*, not the code.
> Plates that are frontal, large and in focus read near-perfectly
> (verified: `KBV829X` at 0.99). Plates at a sharp angle or far away may have
> characters misread (e.g. `7`↔`2`, `C`↔`3`) — that needs a camera positioned
> for the lane, or a model fine-tuned on local plates (drop weights into the
> env vars above).

### Live annotated preview (MJPEG)

While a camera is under analysis, the dashboard shows a **Preview** button that
streams annotated frames (bounding boxes + labels + track IDs):

```
GET /api/cameras/{id}/preview.mjpg?token=<JWT>
```

It's a `multipart/x-mixed-replace` MJPEG stream (token in the query string
because `<img>` tags can't send auth headers), downscaled to 960px @ ~JPEG-75.

### Phase 4 — analytics

Aggregation + search over the rows the pipeline writes (SQL `GROUP BY`; the
dialect-specific hour/day bucketing supports SQLite and PostgreSQL):

| Endpoint | Returns |
|----------|---------|
| `GET /api/analytics/summary` | totals, by-object-type, unique tracks, events-by-type, vehicle-colour & animal-species breakdowns, **peak hour**, **entering/leaving** (from camera direction) |
| `GET /api/analytics/timeseries?metric=&interval=hour\|day` | bucketed counts for detections/vehicles/animals/humans/events (trend lines) |
| `GET /api/analytics/heatmap?camera_id=&grid=` | spatial grid of detection-centroid density, normalised to the camera frame |
| `GET /api/analytics/search` | historical search by text/object-type/colour/plate/species/camera/time |

All accept `camera_id`, `since`, `until` (ISO). The dashboard renders a summary
panel, a canvas heatmap (per-camera selector) and a search form.

## Architecture

```
IP camera ─ RTSP/ONVIF ─▶ Camera Manager ─▶ Stream Processor ─▶ AI Engine (Phase 2)
                                                                      │
                          Events ◀── Analytics ◀── Detection/Tracking ┘
                            │
            Dashboard • Reports • Alerts • APIs
```

Design principles: zero-touch onboarding, model-agnostic pipeline, event-driven,
privacy by design (no biometric ID by default), edge-first, plug-in extensible.

## Quick start (Windows / PowerShell)

```powershell
# 1. Create a venv with a standard CPython 3.13 (not the mingw/Inkscape one)
py -3.13 -m venv .venv

# 2. Install dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Configure (optional — sensible dev defaults otherwise)
Copy-Item .env.example .env

# 4. Run
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8077
```

Then open **http://127.0.0.1:8077/** (dashboard) or **/docs** (API).

On first run a bootstrap admin is created from `.env`
(`admin@avap.local` / `changeme`) — **change this password immediately.**

> The heavy CV deps (`opencv-python-headless`, `onvif-zeep`, `WSDiscovery`) are
> imported lazily. The app boots and the API works without them; camera probing
> and snapshots simply report "unavailable" until they're installed.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Onboarding a camera (API)

```http
POST /api/cameras
{ "name": "Sekenani Gate Lane 1", "ip_address": "192.168.1.64",
  "username": "admin", "password": "secret", "location": "Sekenani Gate",
  "direction": "Entering", "lane": "1" }
```

The camera is created immediately and probed in the background; poll
`GET /api/cameras/{id}` for detected `status`, `resolved_rtsp_url`, `width`,
`height`, `fps`, `codec`, `ptz_supported`. Use `POST /api/cameras/test-connection`
to probe synchronously without saving.

## Project layout

```
app/
  api/routes/      auth, users, cameras, analysis, recognition, analytics,
                   events, system
  core/            security (JWT/bcrypt), rbac, audit
  models/          SQLAlchemy ORM — full schema
  schemas/         Pydantic request/response models
  services/
    camera_manager/  onvif discovery, rtsp prober, probe orchestration
    streaming/       health, snapshot/clip capture
    storage/         pluggable media storage (local backend)
    ai/              detector (YOLO), tracking, event bus, pipeline, manager,
                     persistence, recognition/ (colour, plate, species, …)
    analytics.py     summary, time-series, heatmap, historical search
  web/             dashboard templates + static assets
  config.py  database.py  bootstrap.py  main.py
tests/             smoke + AI + recognition tests
```

## Roadmap

- **Phase 1 — Core infrastructure:** ✅ done.
- **Phase 2 — AI pipeline:** ✅ done — frame extraction, YOLO11 detection,
  ByteTrack tracking, event bus, configurable inference (every Nth frame).
- **Phase 3 — Specialized recognition:** ✅ done — plate OCR, vehicle
  colour/body-type, species mapping, human behaviour, live MJPEG preview.
  Make/model and SAM2 segmentation remain plug-in stubs.
- **Phase 4 — Analytics:** ✅ done — traffic stats, peak hours, trend
  time-series, heatmaps, historical search. (Queue/dwell analysis is a
  natural Phase 4.5 extension on the same data.)
- **Phase 5 — Rules & automation:** user rules, alert engine, integrations,
  barrier/gate control.
- **Phase 6 — Enterprise:** multi-tenant, multi-site, edge↔cloud sync, HA,
  GPU orchestration, model versioning.

## Notes for production

- Stored camera passwords should be **encrypted at rest** (currently plaintext
  column for unattended reconnection — flagged in `app/models/camera.py`).
- Swap SQLite for PostgreSQL via `AVAP_DATABASE_URL` and adopt Alembic
  migrations instead of `create_all`.
- Put the app behind TLS and set a strong `AVAP_SECRET_KEY`.
