"""Vehicle make recognition via CLIP zero-shot (no training).

Uses open_clip (ViT-B-32) to match a vehicle crop against a list of make prompts —
"a photo of a Toyota car" etc. — and returns the best-scoring make. Gets common
brands well (Toyota, Nissan, Mazda, Land Rover, …); it's brand-level, not trim-level
(a fine-tuned CompCars/Stanford-Cars ONNX would be needed for exact models like
"Prado"). Runs on the async worker pool (encode is ~100-300 ms on CPU).
"""
from __future__ import annotations

import logging
from typing import Any

from app.services.ai.detector.base import TrackedObject
from app.services.ai.recognition.base import Frame, Recognizer

logger = logging.getLogger(__name__)

# Common makes on Kenyan roads — keep the list tight so CLIP's scores stay separable.
MAKES = [
    "Toyota", "Nissan", "Mazda", "Mitsubishi", "Subaru", "Honda", "Land Rover",
    "Suzuki", "Isuzu", "Mercedes-Benz", "BMW", "Volkswagen", "Ford", "Hyundai",
    "Kia", "Volvo", "Jeep", "Lexus", "Audi", "Peugeot",
]


class VehicleMakeClipRecognizer(Recognizer):
    name = "vehicle_make_clip"
    is_async = True

    def __init__(self, min_conf: float = 0.30) -> None:
        self._min = min_conf
        self._model = None
        self._preprocess = None
        self._text_feats = None

    def _lazy(self) -> bool:
        if self._model is not None:
            return True
        try:
            import clip
            import torch

            # OpenAI's `clip` pulls ViT-B/32 (~338 MB) from a fast Azure CDN — reliable, unlike the
            # open-clip HuggingFace path which stalls on unauthenticated rate limits here.
            model, preprocess = clip.load("ViT-B/32", device="cpu")
            model.eval()
            # Prompt ensemble per make (averaged) sharpens CLIP's brand separation a little.
            templates = ["a photo of a {} car", "a {} vehicle", "a {} SUV", "the logo of a {} car"]
            with torch.no_grad():
                feats = []
                for m in MAKES:
                    tok = clip.tokenize([t.format(m) for t in templates])
                    e = model.encode_text(tok)
                    e = e / e.norm(dim=-1, keepdim=True)
                    e = e.mean(dim=0)
                    feats.append(e / e.norm())
                tf = torch.stack(feats)
            self._model = model
            self._preprocess = preprocess
            self._text_feats = tf
            self._tokenize = clip.tokenize
            logger.info("CLIP make recognizer ready (%d makes)", len(MAKES))
            return True
        except Exception:
            logger.exception("CLIP make recognizer failed to load (is the 'clip' package installed?)")
            return False

    def applies_to(self, object_type: str) -> bool:
        return object_type == "vehicle"

    def recognize(self, crop: Frame, obj: TrackedObject) -> dict[str, Any]:
        if crop is None or getattr(crop, "size", 0) == 0 or not self._lazy():
            return {}
        try:
            import cv2
            import torch
            from PIL import Image

            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            img = self._preprocess(Image.fromarray(rgb)).unsqueeze(0)
            with torch.no_grad():
                f = self._model.encode_image(img)
                f = f / f.norm(dim=-1, keepdim=True)
                sims = (100.0 * f @ self._text_feats.T).softmax(dim=-1)[0]
                idx = int(sims.argmax())
                conf = float(sims[idx])
            if conf >= self._min:
                return {"make": MAKES[idx], "make_confidence": round(conf, 3)}
        except Exception:  # pragma: no cover - recognisers must never raise
            logger.exception("CLIP make recognize failed")
        return {}
