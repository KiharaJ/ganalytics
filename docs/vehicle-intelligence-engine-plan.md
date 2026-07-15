# Vehicle Intelligence Engine — Design Plan

> Status: **proposal for review** (no code written yet)
> Author: drafted 2026-06-25
> Scope: turn the existing per-vehicle recognition into a full "Vehicle Intelligence Engine"
> producing the example output card (type, body, make/model, colour, plate, direction,
> speed, class, trailer, occupants).

---

## 1. Why this is mostly additive (the good news)

The data model already anticipated this module. The following columns **exist today but are
never populated** (`app/models/detection.py`):

| Table | Columns already present, unused |
|---|---|
| `Vehicle` | `make`, `model`, `year_estimate`, `axles`, `has_trailer`, `classification` |
| `VehiclePass` | `direction`, `speed_kmh`, `occupants` |
| `LicensePlate` | `plate_type` (diplomatic / military / …) |

So most work is: **(a)** add a `Recognizer` plug-in that produces the attribute, **(b)** wire
that attribute into the existing column in `persistence.py`, **(c)** project it through the
`/api/integration` feed, **(d)** show it on the UI card. No DB migration for the columns above;
the JSON `attributes` field also absorbs anything new without a migration.

The plug-in contract (`recognition/base.py`) is the whole extension surface: `applies_to()` +
`recognize() -> dict`, returning `{}` on no-result, never raising. Fast recognizers run inline;
slow ones (OCR-class) run on the worker pool. **Every capability below is one recognizer**,
except the *Vehicle class* aggregator (§4), which is a second-pass finalizer.

---

## 2. Capability map — recognizer, model, effort, tier

Effort: S = ≤1 day, M = 2–4 days, L = 1–2 weeks (incl. model sourcing/validation).
Tier 1 = data we already have · Tier 2 = needs a model/rules but works on current cameras ·
Tier 3 = needs specific camera placement/hardware.

| # | Capability | Recognizer / mechanism | Model | Effort | Tier |
|---|---|---|---|---|---|
| 1 | Vehicle **type** (Car/Truck/Bus/Motorcycle/Bicycle) | `VehicleTypeRecognizer` | none (detector label) | — | ✅ done |
| 2 | **Colour** | `VehicleColorRecognizer` | none (HSV) | — | ✅ done |
| 3 | **Registration** (plate + country) | `LicensePlateRecognizer` | ANPR ONNX | — | ✅ done |
| 4 | **Direction** (Entering/Exiting) | `DirectionResolver` — motion vector × camera in-axis | none | S | 1 |
| 5 | **Speed (km/h)** | `SpeedEstimator` — px/s × ground-plane scale | none + per-cam calibration | M | 1→2 |
| 6 | **Body style** (SUV/Sedan/Pickup/Van/Hatchback) | `BodyStyleRecognizer` | MobileNet/ResNet classifier (ONNX) | M | 2 |
| 7 | **Make / Model** | `MakeModelRecognizer` (async, like OCR) | fine-grained CNN (CompCars-style) | L | 2 |
| 8 | **Year (estimate)** | head of #7 | same | (incl. #7) | 2 |
| 9 | **Trailer** (yes/no) | `TrailerRecognizer` — geometry / towed-unit detect | none or YOLO-World | M | 2 |
| 10 | **Company branding / Tour operator** | `BrandingRecognizer` — scene-text OCR / logo | PaddleOCR or logo model | L | 2 |
| 11 | **Vehicle class** (taxi/gov/military/police/tour/emergency/construction/agri/bus/truck) | `VehicleClassifier` **aggregator** (§4) | rules + #7/#10 + YOLO-World | M | 2 |
| 12 | Construction / Agricultural / Emergency *machinery* | YOLO-World open-vocab labels feed #11 | CLIP (already cached) | S | 2 |
| 13 | **Number of axles** | `AxleRecognizer` — wheel detect on side crop | YOLO-World "wheel" | M | **3** |
| 14 | **Wheel count** | same as #13 | same | (incl. #13) | **3** |
| 15 | **Occupants / Passenger count / Driver-seat occupied** | `OccupancyRecognizer` — cabin head detect | head/face detector | L | **3** |

---

## 3. Tier-3 reality check (hardware, not just code)

These three cannot work from a standard frontal gate camera. Calling this out **now** because
they change the camera/BOM spec, not the software:

- **Axles / Wheel count (#13/#14):** wheels are only visible from a **side/profile** view.
  Needs a dedicated roadside camera perpendicular to travel, ideally with a trigger loop or a
  defined capture zone. From Sekenani's frontal gate cam: not possible. Accuracy on a proper
  profile cam: good for trucks (the high-value case for axle-based tolling).
- **Occupants / driver-seat / passenger count (#15):** must see *through the windshield*.
  Needs a dedicated low-angle front camera, anti-glare (polarizer), and frequently **IR
  illumination** for shade/tint. Outdoor daylight glare makes this unreliable without that rig.
  Your example card ("4 occupants, driver yes, 3 passengers") implies a purpose-built lane.
  Recommendation: scope as a **separate "occupancy lane" deployment**, not part of the gate cam.

If axles/occupants are required, the next decision is hardware placement — I'd want to confirm
that before building #13/#15, otherwise we'd ship recognizers that can't see their subject.

---

## 4. The "Vehicle class" aggregator (#11) — design note

`taxi / government / military / police / tour / emergency / construction / agricultural / bus /
truck` is **not** one model. It is a deterministic-first rule layer that consumes the other
recognizers' outputs, so it must run **after** them (a second pass / finalizer, not a per-crop
recognizer). Priority order, highest-confidence signal wins:

1. **Plate-prefix rules (deterministic, highest trust)** — Kenyan series:
   `GK…` → Government · diplomatic `CD/UN` → Diplomatic · military series → Military.
   Stored as editable rules (config or a small `plate_class_rules` table) so KWS/admin can tune.
2. **Detector / YOLO-World label** — `bus`, `truck`, `ambulance`, `fire truck`, `excavator`,
   `tractor` → Bus/Truck/Emergency/Construction/Agricultural (#12 supplies the open-vocab labels).
3. **Branding / livery OCR (#10)** — known tour-operator names → Tour vehicle; "TAXI"/sacco
   livery → Taxi.
4. **Visual cue** — roof light-bar → Police/Emergency (lower confidence, corroborating only).

Output: `classification` (string) + `class_confidence` + `class_basis` (which rule fired) into
`Vehicle.classification` and `Vehicle.attributes`. Surfaced on the pass + card.

> Maasai Mara relevance: this layer + #7 + #10 is the highest-value slice — it produces
> "White Toyota Land Cruiser Prado · Tour vehicle · [Operator] · Entering" for safari traffic,
> and cleanly separates `GK` government / KWS vehicles from paying tour vehicles at ticketing.

---

## 5. Data & integration changes

### 5.1 Persistence (`app/services/ai/persistence.py`)
- `_persist_specialized()` for vehicles: also write `make`, `model`, `year_estimate`,
  `has_trailer`, `classification` from `attrs` (columns already exist).
- `LicensePlate`: set `plate_type` from the class aggregator's plate-prefix result.
- `_record_vehicle_pass()`: populate `direction` (from #4, **per-pass motion**, not the static
  `cam.direction` label), `speed_kmh` (#5), `occupants` (#15), and denormalise
  `make`/`model`/`classification` onto the pass for one-row consumers.

### 5.2 VehiclePass denormalisation (one migration)
Add to `VehiclePass` (so a ticketing consumer needs a single row): `make`, `model`,
`classification`, `class_confidence`. The DB auto-migrates added columns on startup (SQLite),
consistent with existing behaviour — low risk.

### 5.3 Integration feed (`app/api/routes/integration.py`)
- Extend `_pass_dict()` to include `make`, `model`, `year_estimate`, `classification`,
  `speed_kmh`, `occupants`, `has_trailer`, `direction`. Purely additive — existing consumers
  ignore unknown keys.
- `/state` snapshot: include the live vehicle's new attributes via the presence payload
  (already carries `plate`/`color`/`vehicle_type`; extend with make/model/class).

### 5.4 Presence payload (`pipeline.py`)
The `TOPIC_PRESENCE` publish already threads `plate/color/vehicle_type` per track; add
`make/model/classification/direction/speed_kmh` from the per-track dicts so the snapshot,
events, and pass record all see them.

---

## 6. Example card → field source mapping

| Card field | Value in example | Source in this design |
|---|---|---|
| Detected | Toyota Land Cruiser Prado | #7 Make/Model |
| Confidence | 98% | #7 model confidence |
| Body | SUV | #6 Body style |
| Color | White | #2 (live) |
| Registration | KDG 234M | #3 plate (live) |
| Direction | Entering | #4 motion × camera in-axis |
| Speed | 16 km/h | #5 px/s × calibration |
| Occupants | 4 | #15 (Tier-3 hardware) |
| Driver Seat Occupied | Yes | #15 |
| Passenger Count | 3 | #15 (occupants − driver) |
| Trailer | No | #9 |
| Class (chip) | Tour / Govt / … | #11 aggregator |

UI: extend the existing edit-camera/monitoring vehicle card to render the above, with absent
fields hidden (graceful degradation already used by `_describe()` in `pipeline.py`).

---

## 7. Recommended build order

**Phase A — Tier-1, no models (≈2–3 days).** #4 Direction, #5 Speed (+ calibration UI), #9
Trailer. Fills the card's Direction/Speed/Trailer using data we already compute. Immediate,
low-risk, demoable.

**Phase B — Identity (≈1.5–2 weeks).** #6 Body style first (reliable), then #7/#8 Make/Model
(async recognizer, ONNX, mirrors the plate-OCR retry pattern). Validate on local Kenyan traffic;
expect to fine-tune. This is the "wow" — and the most Mara-relevant.

**Phase C — Classification (≈3–5 days).** #10 Branding OCR + #11 class aggregator + #12
YOLO-World machinery labels. Deterministic plate-prefix rules land high accuracy fast.

**Phase D — Tier-3, gated on hardware decision.** #13/#14 axles (profile cam) and #15 occupancy
(windshield lane). Do **not** start until camera placement is confirmed.

---

## 7a. Phase B — built (make/model/year + body style)

Status: **infrastructure shipped, dormant until weights are provided.** Mirrors the
plate-OCR pattern — with no model configured the recognizer returns nothing and
`vehicle_classifier_available()` is False, so the registry leaves it out. Nothing
is fabricated.

What's wired:
- `recognition/classifier.py` — generic ONNX image classifier (lazy, thread-safe,
  CPU). Resize → RGB → ImageNet-normalise → softmax/argmax → label.
- `recognition/vehicle_classifier.py` — async `VehicleClassifierRecognizer` running
  the make/model + body-style classifiers, emitting make/model/year_estimate/
  model_confidence + body_style/body_style_confidence.
- Pipeline async path generalised: plate OCR **and** classification now retry across
  frames (best-confidence wins, each stops once confident); make/model threads into
  the live identity (`White Toyota Land Cruiser (KDG234M)`).
- Persistence: `Vehicle.make/model/year_estimate` populated; a **Vehicle Identified**
  event is logged; `VehiclePass` denormalises make/model/year_estimate/body_style;
  the `/api/integration/vehicle-passes` feed exposes them. Columns auto-migrate.

**Activating it — drop in a model:**
```
# .env (AVAP_ prefix)
AVAP_AI_MAKEMODEL_MODEL=./models/makemodel.onnx
AVAP_AI_MAKEMODEL_LABELS=./models/makemodel_labels.json   # ["Toyota|Land Cruiser Prado|2014", ...]
AVAP_AI_MAKEMODEL_INPUT=224
AVAP_AI_BODY_STYLE_MODEL=./models/bodystyle.onnx
AVAP_AI_BODY_STYLE_LABELS=./models/bodystyle_labels.json  # ["SUV","Sedan","Pickup","Van",...]
```
Model contract: single NCHW float32 RGB input at `INPUT`×`INPUT`, ImageNet
mean/std; one logits/probabilities output over the label set. Labels file is a JSON
list (index = class), `Make|Model|Year` for make/model (year optional). Restart to
load. If your model differs (input size/normalisation), adjust `classifier.py`'s
`_preprocess` / settings — it's the single seam.

**Still TODO for production accuracy:** source/fine-tune a Kenyan-fleet make/model
net (Probox, Vitz, Noah, Hilux, Prado…) and a body-style net; collect labelled
gate crops. Year stays an estimate — surface as a range in any UI.

## 8. Honest risks / caveats

- **Year accuracy is poor industry-wide** — surface as a range ("~2014–2018"), not a point.
- **Make/Model** generic models skew to US/Chinese markets; Kenyan fleet (Probox, Vitz, Noah,
  Hilux, Prado…) will need fine-tuning on local crops to hit the example's 98%. Budget data
  collection time.
- **Speed** is only as good as the per-camera calibration; uncalibrated cameras should report
  *no* speed rather than a wrong one.
- **CPU budget:** #7 and #10 are heavy. Run them async (worker pool), once per track on the
  best-framed crop, exactly like plate OCR — not every frame.
- **Tier-3** items can't be faked from the wrong viewpoint; better to report "not available on
  this camera" than a fabricated number.
