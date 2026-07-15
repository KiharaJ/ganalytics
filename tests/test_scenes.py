"""Scene-module + web-source unit tests (no network / no models)."""
from __future__ import annotations

from app.services.ai.scenes import DEFAULT_SCENE, get_scene, scene_catalog
from app.services.streaming import source as src


def test_scene_registry_defaults_to_parking() -> None:
    assert get_scene(None).key == "parking"
    assert get_scene("nonsense").key == "parking"      # unknown → default, never None
    assert get_scene("livestock").key == "livestock"
    assert DEFAULT_SCENE == "parking"
    keys = {s["key"] for s in scene_catalog()}
    assert {"parking", "livestock"} <= keys


def test_parking_scene_emits_no_generic_metrics() -> None:
    park = get_scene("parking")
    snap = {"active": [{"object_type": "vehicle", "kind": "car", "label": "White Car"}]}
    assert park.observe(snap, 0.0) == []
    assert park.intrusions(snap) == []
    assert park.detector_classes() is None          # keep configured detector
    assert "vehicle" in park.interest_types()


def test_livestock_headcount_and_intrusion() -> None:
    liv = get_scene("livestock")
    snap = {"active": [
        {"object_type": "animal", "kind": "cow", "label": "Cow #1"},
        {"object_type": "animal", "kind": "cow", "label": "Cow #2"},
        {"object_type": "animal", "kind": "sheep", "label": "Sheep #1"},
        {"object_type": "human", "kind": "person", "label": "Person #1"},
    ]}
    obs = {(o["metric"], o["label"]): o["value"] for o in liv.observe(snap, 0.0)}
    assert obs[("headcount", "cow")] == 2.0
    assert obs[("headcount", "sheep")] == 1.0
    assert obs[("headcount", "total")] == 3.0        # animals only; person excluded
    intr = liv.intrusions(snap)
    assert any(i["object_type"] == "human" for i in intr)
    assert liv.build_recognizers()[0].name == "animal_species"
    assert "cow" in liv.detector_classes()


def test_source_resolver_classification() -> None:
    # rtsp passthrough (no network)
    assert src.resolve("rtsp", None, "rtsp://cam/s") == "rtsp://cam/s"
    # direct hls passthrough
    assert src.resolve("hls", "https://h/x.m3u8", None) == "https://h/x.m3u8"
    # is_hls discriminates http(s) from rtsp
    assert src.is_hls("https://h/x.m3u8") and src.is_hls("http://h/x")
    assert not src.is_hls("rtsp://cam/s") and not src.is_hls(None)
    # web without a stream_url can't resolve
    assert src.resolve("web", None, None) is None
