"""Presence/dwell identity tests — the plate-aware matching that stops a departed
vehicle's plate from "sticking" to whatever parks in its spot next (the KCS66 bug),
and the fuzzy plate merge that collapses OCR jitter to one registration."""
from __future__ import annotations

from app.services.ai.detector.base import TrackedObject
from app.services.ai.dwell import DwellTracker, plates_match


def veh(track_id: str, bbox=(100.0, 100.0, 60.0, 40.0)) -> TrackedObject:
    return TrackedObject(label="car", object_type="vehicle", confidence=0.9,
                         bbox=bbox, track_id=track_id)


def kinds(events):
    return [k for k, _ in events]


def test_plates_match_fuzzy_and_distinct() -> None:
    assert plates_match("KCS66", "KCS66")
    assert plates_match("KCS66", "KCS660")      # 1 insert — OCR jitter, same car
    assert plates_match("KCS660", "KCS662")     # 1 substitution
    assert not plates_match("KCS66", "KDG123")  # clearly different vehicle
    assert not plates_match("KCS66", None)       # unknown never asserts a match
    assert not plates_match("KCS66", "KCS6600")  # 2 edits — beyond tolerance


def test_same_car_bytetrack_churn_stays_one_presence() -> None:
    """A parked car whose ByteTrack id churns (t1 -> t2) in the same spot must
    remain ONE presence — not be re-counted."""
    d = DwellTracker(expiry_s=20.0)
    plate = {"t1": "KAR252H"}
    assert kinds(d.update([veh("t1")], 0.0, plate)) == ["arrived"]
    # new id, same box, same plate read → same presence, no new arrival
    plate["t2"] = "KAR252H"
    ev = d.update([veh("t2")], 5.0, plate)
    assert kinds(ev) == []
    assert len(d.presences) == 1


def test_bay_takeover_retires_stale_plate() -> None:
    """The KCS66 bug: car A (KCS66) parks, leaves; car B parks in the same spot.
    Once B's plate reads differently, A's presence must be retired (its plate must
    NOT keep showing on B)."""
    d = DwellTracker(expiry_s=20.0)
    plate = {"t1": "KCS66"}
    d.update([veh("t1")], 0.0, plate)                 # A arrives, anchor = KCS66
    p = next(iter(d.presences.values()))
    assert p.anchor_plate == "KCS66"

    # B rolls into the same bay before A's presence expires; its plate isn't read yet,
    # so it fuses onto A's presence (position-only, identity unknown).
    d.update([veh("t2")], 3.0, plate)
    assert len(d.presences) == 1

    # B's plate is now read — and it's a different car.
    plate["t2"] = "KDG123X"
    ev = d.update([veh("t2")], 6.0, plate)
    assert "left" in kinds(ev)                         # A's stale presence retired
    # The surviving/next presence must not carry KCS66.
    for _pr in d.presences.values():
        assert _pr.anchor_plate != "KCS66"


def test_different_plate_never_merges_into_wrong_presence() -> None:
    """A detection whose plate contradicts an overlapping presence starts its own."""
    d = DwellTracker(expiry_s=20.0)
    d.update([veh("t1")], 0.0, {"t1": "KCS66"})
    # Same location, but a KNOWN different plate → must be a separate presence.
    ev = d.update([veh("t2", bbox=(105.0, 100.0, 60.0, 40.0))], 1.0,
                  {"t1": "KCS66", "t2": "KDG123X"})
    assert "arrived" in kinds(ev)
    assert len(d.presences) == 2


def test_class_flicker_duplicate_presences_collapse() -> None:
    """One pickup detected as both a 'car' box and a 'truck' box (overlapping) with the
    same plate must collapse to a SINGLE presence, not register twice."""
    d = DwellTracker(expiry_s=20.0, iou_match=0.2)
    # Two overlapping boxes for the same physical vehicle, distinct tracks.
    car = TrackedObject("car", "vehicle", 0.8, (100.0, 100.0, 60.0, 40.0), "t1")
    truck = TrackedObject("truck", "vehicle", 0.7, (108.0, 102.0, 62.0, 42.0), "t2")
    d.update([car, truck], 0.0, {})            # two presences form (plates not read yet)
    assert len(d.presences) == 2
    # Both read the same plate → they are one vehicle → collapse to one.
    d.update([car, truck], 3.0, {"t1": "KAR252H", "t2": "KAR252H"})
    assert len(d.presences) == 1
    survivor = next(iter(d.presences.values()))
    assert survivor.track_ids == {"t1", "t2"}


def _pipeline():
    from app.services.ai.events import EventBus
    from app.services.ai.pipeline import CameraPipeline
    return CameraPipeline(1, "rtsp://x", EventBus())


def test_plate_assigned_to_containing_vehicle_not_smallest_neighbour() -> None:
    """Tightly-packed parking: a plate on the larger pickup whose centre also falls
    inside a smaller neighbour's box must go to the pickup it sits ON."""
    pl = _pipeline()
    pickup = ("pickup", 500, 200, 300, 400)   # larger box
    honda = ("honda", 760, 210, 220, 380)     # smaller box, overlaps pickup's edge
    vehicles = [pickup, honda]
    # Plate low + centred on the pickup's front bumper.
    assert pl._assign_plate_to_vehicle(
        {"x": 610, "y": 540, "w": 100, "h": 40}, vehicles) == "pickup"
    # A plate genuinely low+centred on the honda goes to the honda.
    assert pl._assign_plate_to_vehicle(
        {"x": 830, "y": 520, "w": 90, "h": 36}, vehicles) == "honda"
    # A plate only 40% inside any box (below the containment floor) is unassigned.
    assert pl._assign_plate_to_vehicle(
        {"x": 440, "y": 560, "w": 100, "h": 40}, vehicles) is None


def test_plate_country_correction_and_foreign_passthrough() -> None:
    from app.services.ai.recognition.plate import correct_plate_text
    # Kenya AAANNNA: letter↔digit class errors are fixed...
    assert correct_plate_text("KBV8Z9X", "Kenya") == "KBV829X"   # Z→2 in a digit slot
    assert correct_plate_text("KAR2S2H", "Kenya") == "KAR252H"   # S→5 in a digit slot
    assert correct_plate_text("K8V829X", "Kenya") == "KBV829X"   # 8→B in a letter slot
    # ...but a valid char and a letter↔letter misread are left alone.
    assert correct_plate_text("KBV829X", "Kenya") == "KBV829X"
    assert correct_plate_text("NBV829X", "Kenya") == "NBV829X"
    # Foreign / unknown country is never coerced into a Kenyan shape.
    assert correct_plate_text("1ABC234", "South Africa") == "1ABC234"
    assert correct_plate_text("ABC1234", None) == "ABC1234"
    assert correct_plate_text("KCS66", "Kenya") == "KCS66"        # length ≠ template


def test_plate_consensus_voting() -> None:
    pl = _pipeline()
    # The correct 'K' outvotes intermittent N/A first-char misreads.
    reads = [("KBV829X", 0.9), ("NBV829X", 0.7), ("KBV829X", 0.85),
             ("ABV829X", 0.6), ("KBV829X", 0.88)]
    assert pl._plate_consensus(reads)[0] == "KBV829X"
    # Length is voted too: majority 6-char reads beat a stray truncated read.
    reads2 = [("KCS660", 0.9), ("KCS662", 0.85), ("KCS660", 0.88), ("KCS66", 0.5)]
    assert len(pl._plate_consensus(reads2)[0]) == 6


def test_merge_plate_votes_and_corrects() -> None:
    pl = _pipeline()
    for t, c in [("KBV8Z9X", 0.9), ("NBV829X", 0.7), ("KBV829X", 0.92), ("KBV829X", 0.9)]:
        pl._merge_plate("trk", {"plate_text": t, "plate_confidence": c,
                                "plate_country": "Kenya"}, {})
    assert pl._plate_text["trk"] == "KBV829X"


def test_finetuned_ocr_backend_resolution(tmp_path=None) -> None:
    import tempfile
    from pathlib import Path
    from app.config import settings
    from app.services.ai.recognition import plate as P

    d = Path(tempfile.mkdtemp())
    onnx = d / "ft.onnx"; onnx.write_text("x")
    cfg = d / "ft.yaml"; cfg.write_text("x")
    saved = (settings.ai_plate_ocr_model_path, settings.ai_plate_ocr_config_path)
    try:
        # Nothing configured → hub model.
        settings.ai_plate_ocr_model_path = None
        settings.ai_plate_ocr_config_path = None
        kw, desc = P._resolve_ocr_backend()
        assert kw == {"hub_ocr_model": settings.ai_plate_ocr_model} and "hub" in desc
        # Both present → fine-tuned model replaces the hub.
        settings.ai_plate_ocr_model_path = str(onnx)
        settings.ai_plate_ocr_config_path = str(cfg)
        kw, desc = P._resolve_ocr_backend()
        assert kw == {"onnx_model_path": str(onnx), "plate_config_path": str(cfg)}
        assert "fine-tuned" in desc
        # Model path set but file/config missing → safe fallback to hub.
        settings.ai_plate_ocr_model_path = str(d / "missing.onnx")
        assert "hub" in P._resolve_ocr_backend()[1]
        settings.ai_plate_ocr_model_path = str(onnx)
        settings.ai_plate_ocr_config_path = None
        assert "hub" in P._resolve_ocr_backend()[1]
    finally:
        settings.ai_plate_ocr_model_path, settings.ai_plate_ocr_config_path = saved


def test_box_iou_dedup_threshold() -> None:
    pl = _pipeline()
    a = {"x": 610, "y": 540, "w": 100, "h": 40}
    b = {"x": 612, "y": 541, "w": 100, "h": 40}
    far = {"x": 900, "y": 100, "w": 100, "h": 40}
    assert pl._box_iou(a, b) >= 0.3      # same plate, two crops → deduped
    assert pl._box_iou(a, far) == 0.0    # unrelated boxes kept separate
