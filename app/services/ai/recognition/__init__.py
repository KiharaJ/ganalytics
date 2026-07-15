"""Phase 3 specialized recognition: colour, plate OCR, species, body type."""
from app.services.ai.recognition.base import Recognizer
from app.services.ai.recognition.registry import build_recognizers, run_recognizers

__all__ = ["Recognizer", "build_recognizers", "run_recognizers"]
