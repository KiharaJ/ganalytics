"""Validate the make/brand + body-style + make/model classifiers on LIVE vehicles.

Grabs one frame from camera 1's RTSP, detects vehicles, and for each runs:
  - the integrated VehicleClassifierRecognizer (what the pipeline actually uses)
  - raw top-3 brand and top-3 body-style (for insight into confidence)

Run after training: .venv/Scripts/python.exe scripts/validate_classifiers.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on path


def _top(classifier, crop, k=3):
    import json

    import numpy as np

    classifier._ensure_loaded()
    sess = classifier._session
    labels = classifier._labels
    img = classifier._preprocess(crop)
    out = np.asarray(sess.run(None, {sess.get_inputs()[0].name: img})[0]).ravel()
    e = np.exp(out - out.max())
    p = e / e.sum()
    idx = p.argsort()[-k:][::-1]
    return [(labels[i], round(float(p[i]), 3)) for i in idx]


def main():
    import cv2

    from app.config import get_settings
    from app.database import SessionLocal
    from app.models.camera import Camera
    from app.services.ai.detector import build_detector
    from app.services.ai.recognition import classifier as C
    from app.services.ai.recognition.vehicle_classifier import VehicleClassifierRecognizer

    get_settings.cache_clear()
    C.reset_classifiers()

    # URL from argv[1], else camera 1's resolved RTSP URL.
    url = sys.argv[1] if len(sys.argv) > 1 else None
    if not url:
        db = SessionLocal()
        cam = db.get(Camera, 1)
        db.close()
        url = cam.resolved_rtsp_url
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    ok, frame = cap.read()
    cap.release()
    print("frame:", ok, None if not ok else frame.shape)
    if not ok:
        raise SystemExit("could not grab a frame (RTSP busy / camera offline?)")

    brand = C.get_brand_classifier()
    body = C.get_body_style_classifier()
    print("brand available:", bool(brand and brand.available()),
          "| body available:", bool(body and body.available()))

    det = build_detector()
    objs = [o for o in det.track(frame) if o.object_type == "vehicle"]
    print(f"vehicles detected: {len(objs)}\n")
    rec = VehicleClassifierRecognizer()
    for i, o in enumerate(objs[:6]):
        x, y, w, h = (int(v) for v in o.bbox)
        crop = frame[max(0, y):y + h, max(0, x):x + w]
        if crop.size == 0:
            continue
        attrs = rec.recognize(crop, o)
        print(f"vehicle #{i} ({o.label}, {w}x{h}px):")
        print(f"  integrated -> make={attrs.get('make')!r} (basis={attrs.get('make_basis')},"
              f" conf={attrs.get('make_confidence') or attrs.get('model_confidence')})"
              f" model={attrs.get('model')!r} body={attrs.get('body_style')!r}"
              f" (conf={attrs.get('body_style_confidence')})")
        if brand and brand.available():
            print("  brand  top3:", _top(brand, crop))
        if body and body.available():
            print("  body   top3:", _top(body, crop))


if __name__ == "__main__":
    main()
