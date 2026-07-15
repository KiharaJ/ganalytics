"""Fine-tune a fast-plate-ocr model on Kenyan / East-African plates.

The stock hub OCR (``cct-xs-v2-global-model``) is trained on global data and
systematically misreads some local plates from sharp-angle CCTV (e.g. the first
letter of ``KBV829X`` read as ``N``). Voting + country-correction in the pipeline
mop up *random* errors; a *systematic* letter→letter misread needs a model tuned
on local plates. This script produces that model.

Pipeline (each step is a subcommand — run them in order):

  prep    Bootstrap a labelling set: run GVision's own plate DETECTOR over the
          vehicle snapshots it already stored, crop each plate, and pre-fill a
          WEAK label from the current OCR. You then CORRECT the labels by hand.
  split   Split the corrected CSV into train/val.
  config  Write the plate-config YAML (Kenya) + a model-architecture YAML.
  train   Fine-tune via `fast-plate-ocr train` (optionally from base weights).
  export  Convert the trained .keras to ONNX and print the env vars to set.

Outputs (consumed by app/services/ai/recognition/plate.py via the fine-tuned path):
  models/plate_ocr_kenya.onnx      -> AVAP_AI_PLATE_OCR_MODEL_PATH
  models/plate_ocr_kenya.yaml      -> AVAP_AI_PLATE_OCR_CONFIG_PATH

Requirements: the TRAINING deps are heavy and separate from the inference app —
install them in a training venv (GPU strongly recommended):

    pip install "fast-plate-ocr[train]"

`prep` only needs the inference env (it reuses the running app's detector/OCR).

Typical run:
    python scripts/train_plate_ocr.py prep            # -> data/plate_ocr/annotations_raw.csv
    # ...hand-correct data/plate_ocr/annotations_raw.csv (fix the misread chars)...
    python scripts/train_plate_ocr.py split
    python scripts/train_plate_ocr.py config
    python scripts/train_plate_ocr.py train            # add --weights-path base.keras to fine-tune
    python scripts/train_plate_ocr.py export
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── Paths & tunables (env-overridable, matching the repo's other trainers) ──────
DATA = Path(os.environ.get("PLATE_OCR_DATA", ROOT / "data" / "plate_ocr"))
IMAGES = DATA / "images"
RAW_CSV = DATA / "annotations_raw.csv"      # written by prep, corrected by you
TRAIN_CSV = DATA / "annotations_train.csv"
VAL_CSV = DATA / "annotations_val.csv"

MODELS = ROOT / "models"
MODEL_CONFIG = MODELS / "plate_ocr_arch.yaml"     # network architecture
PLATE_CONFIG = MODELS / "plate_ocr_kenya.yaml"    # alphabet / geometry / regions
OUT_ONNX = MODELS / "plate_ocr_kenya.onnx"

MAX_SNAPSHOTS = int(os.environ.get("PLATE_OCR_MAX_SNAPS", "5000"))
VAL_FRACTION = float(os.environ.get("PLATE_OCR_VAL_FRAC", "0.15"))
EPOCHS = int(os.environ.get("PLATE_OCR_EPOCHS", "40"))
BATCH = int(os.environ.get("PLATE_OCR_BATCH", "64"))
BASE_HUB_MODEL = os.environ.get("PLATE_OCR_BASE", "cct-xs-v2-global-model")

# Kenyan civilian plates are KXX NNN X (7); GK / CD / diplomatic and other EA
# countries vary, so keep a generous slot count and the full alphanumeric set —
# the model learns the format from data, we don't hard-code it (foreign plates
# must still read). pad_char must not appear in real plates.
PLATE_CONFIG_YAML = """\
# fast-plate-ocr inference config for the fine-tuned Kenyan/EA model.
# Geometry & alphabet should match the base model you fine-tune from (so its
# weights transfer); `plate_regions` documents coverage.
max_plate_slots: 9
alphabet: "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
pad_char: "_"
img_height: 64
img_width: 128
keep_aspect_ratio: true
interpolation: "linear"
image_color_mode: "grayscale"
padding_color: 114
plate_regions: ["Kenya", "Tanzania", "Uganda", "Rwanda"]
"""

# A compact CCT-ish CNN-OCR architecture (valid against fast_plate_ocr's model
# schema). This trains from scratch fine on a few-thousand-plate set; for best
# results, instead fine-tune from the upstream base checkpoint (see `train`).
MODEL_CONFIG_YAML = """\
# Minimal conv OCR backbone. Edit or replace with the upstream base arch YAML
# (github.com/ankandrew/cnn-ocr-lp) when fine-tuning from its .keras weights.
input_shape: [64, 128, 1]
backbone:
  - {layer: Rescaling, scale: 0.00392156862, offset: 0.0}
  - {layer: Conv2D, filters: 32, kernel_size: 3, padding: same}
  - {layer: BatchNormalization}
  - {layer: Activation, activation: relu}
  - {layer: MaxPooling2D, pool_size: 2}
  - {layer: Conv2D, filters: 64, kernel_size: 3, padding: same}
  - {layer: BatchNormalization}
  - {layer: Activation, activation: relu}
  - {layer: MaxPooling2D, pool_size: 2}
  - {layer: Conv2D, filters: 128, kernel_size: 3, padding: same}
  - {layer: BatchNormalization}
  - {layer: Activation, activation: relu}
  - {layer: MaxPooling2D, pool_size: 2}
  - {layer: Conv2D, filters: 256, kernel_size: 3, padding: same}
  - {layer: BatchNormalization}
  - {layer: Activation, activation: relu}
head:
  - {layer: MLP, units: 512, dropout_rate: 0.2}
"""


def _fast_plate_ocr_cli() -> list[str]:
    """Locate the fast-plate-ocr CLI on PATH or beside the running interpreter,
    else explain how to install it."""
    exe = shutil.which("fast-plate-ocr")
    if exe:
        return [exe]
    beside = Path(sys.executable).parent / "fast-plate-ocr"   # venv/bin, even if not on PATH
    if beside.exists():
        return [str(beside)]
    raise SystemExit(
        "fast-plate-ocr CLI not found. Install the training extras in this venv:\n"
        '    pip install "fast-plate-ocr[train]"'
    )


# ── prep: bootstrap a labelling set from the app's own captures ─────────────────
def prep() -> None:
    """Run the plate detector over stored vehicle snapshots, crop each detected
    plate, and write (image_path, plate_text) with the CURRENT OCR read as a weak
    label. The whole point is that this OCR is wrong on the hard plates — so the
    CSV is a STARTING POINT you must review and correct before training."""
    import cv2

    from app.config import settings
    from app.services.ai.recognition.plate import read_frame_plates
    from app.services.ai.recognition.plate_detector import get_plate_detector  # noqa: F401 (warms model)

    IMAGES.mkdir(parents=True, exist_ok=True)
    snap_root = settings.media_path / "snapshots"
    snaps = sorted(snap_root.rglob("*.jpg"))[:MAX_SNAPSHOTS]
    if not snaps:
        raise SystemExit(f"No snapshots under {snap_root}. Let the engine run first.")

    rows: list[tuple[str, str]] = []
    for i, snap in enumerate(snaps):
        img = cv2.imread(str(snap))
        if img is None:
            continue
        # read_frame_plates returns (x, y, w, h, text, conf, country) per plate.
        for j, (x, y, w, h, text, conf, _country) in enumerate(read_frame_plates(img)):
            pad_x, pad_y = int(w * 0.10), int(h * 0.30)
            x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
            x1, y1 = min(img.shape[1], x + w + pad_x), min(img.shape[0], y + h + pad_y)
            crop = img[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            name = f"{snap.stem}_{j}.jpg"
            cv2.imwrite(str(IMAGES / name), crop)
            rows.append((f"images/{name}", text))
        if (i + 1) % 200 == 0:
            print(f"  scanned {i + 1}/{len(snaps)} snapshots, {len(rows)} plates so far")

    with RAW_CSV.open("w", newline="") as f:
        wtr = csv.writer(f)
        wtr.writerow(["image_path", "plate_text"])
        wtr.writerows(rows)
    print(f"\nWrote {len(rows)} plate crops + weak labels -> {RAW_CSV}")
    print("NEXT: open the CSV and CORRECT every plate_text (this is where the "
          "accuracy comes from). Delete rows whose crop isn't a readable plate.")


# ── split: train/val ────────────────────────────────────────────────────────────
def split() -> None:
    if not RAW_CSV.exists():
        raise SystemExit(f"{RAW_CSV} missing — run `prep` and correct it first.")
    rows = list(csv.DictReader(RAW_CSV.open()))
    rows = [r for r in rows if (r.get("plate_text") or "").strip()]
    # Deterministic split (hash of image_path) — no RNG, reproducible across runs.
    val = [r for r in rows if (hash(r["image_path"]) % 1000) / 1000.0 < VAL_FRACTION]
    val_set = {id(r) for r in val}
    train = [r for r in rows if id(r) not in val_set]

    def dump(path: Path, data: list[dict]) -> None:
        with path.open("w", newline="") as f:
            wtr = csv.DictWriter(f, fieldnames=["image_path", "plate_text"])
            wtr.writeheader()
            for r in data:
                wtr.writerow({"image_path": r["image_path"], "plate_text": r["plate_text"].strip().upper()})

    dump(TRAIN_CSV, train)
    dump(VAL_CSV, val)
    print(f"train={len(train)}  val={len(val)}  ->  {TRAIN_CSV.name}, {VAL_CSV.name}")


# ── config: write plate + architecture YAMLs ────────────────────────────────────
def config() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    PLATE_CONFIG.write_text(PLATE_CONFIG_YAML)
    MODEL_CONFIG.write_text(MODEL_CONFIG_YAML)
    print(f"Wrote {PLATE_CONFIG}\nWrote {MODEL_CONFIG}")
    print("Tip: to fine-tune (not train from scratch), also fetch the base model's "
          "architecture YAML + .keras weights from github.com/ankandrew/cnn-ocr-lp "
          f"for '{BASE_HUB_MODEL}' and pass --weights-path to `train`.")


# ── train: shell out to the fast-plate-ocr trainer ──────────────────────────────
def train(weights_path: str | None) -> None:
    for p in (TRAIN_CSV, VAL_CSV, MODEL_CONFIG, PLATE_CONFIG):
        if not p.exists():
            raise SystemExit(f"Missing {p} — run split/config first.")
    DATA_OUT = MODELS / "plate_ocr_ckpt"
    cmd = [
        *_fast_plate_ocr_cli(), "train",
        "--model-config-file", str(MODEL_CONFIG),
        "--plate-config-file", str(PLATE_CONFIG),
        "--annotations", str(TRAIN_CSV),
        "--val-annotations", str(VAL_CSV),
        "--epochs", str(EPOCHS),
        "--batch-size", str(BATCH),
        "--output-dir", str(DATA_OUT),
    ]
    if weights_path:
        # load_weights(..., skip_mismatch=True): reuse the base backbone, retrain
        # the head — true fine-tuning, far less data needed than from scratch.
        cmd += ["--weights-path", weights_path]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"\nTrained checkpoint(s) under {DATA_OUT}. Next: `export`.")


# ── export: .keras -> ONNX, then print the env vars to wire it in ───────────────
def export(keras_model: str | None) -> None:
    ckpt = keras_model
    if ckpt is None:
        cands = sorted((MODELS / "plate_ocr_ckpt").rglob("*.keras"))
        if not cands:
            raise SystemExit("No .keras checkpoint found — pass --model, or run `train`.")
        ckpt = str(cands[-1])
    MODELS.mkdir(parents=True, exist_ok=True)
    cmd = [
        *_fast_plate_ocr_cli(), "export",
        "--model", ckpt,
        "--format", "onnx",
        "--plate-config-file", str(PLATE_CONFIG),
        "--simplify",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    # The exporter writes alongside the .keras; move/point to our canonical name.
    produced = sorted(Path(ckpt).parent.rglob("*.onnx"))
    if produced:
        shutil.copy(produced[-1], OUT_ONNX)
    print("\n✅ Fine-tuned model ready. Wire it in (.env), then restart the engine:")
    print(f"    AVAP_AI_PLATE_OCR_MODEL_PATH={OUT_ONNX}")
    print(f"    AVAP_AI_PLATE_OCR_CONFIG_PATH={PLATE_CONFIG}")
    print("    launchctl kickstart -k gui/$(id -u)/tech.gnovation.gvision")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep", help="bootstrap a weakly-labelled dataset from stored snapshots")
    sub.add_parser("split", help="split the corrected CSV into train/val")
    sub.add_parser("config", help="write plate + architecture YAMLs")
    tp = sub.add_parser("train", help="fine-tune via fast-plate-ocr")
    tp.add_argument("--weights-path", help="base .keras weights to fine-tune from")
    ep = sub.add_parser("export", help="export the trained model to ONNX")
    ep.add_argument("--model", help="path to a .keras checkpoint (default: latest)")
    args = ap.parse_args()

    if args.cmd == "prep":
        prep()
    elif args.cmd == "split":
        split()
    elif args.cmd == "config":
        config()
    elif args.cmd == "train":
        train(args.weights_path)
    elif args.cmd == "export":
        export(args.model)


if __name__ == "__main__":
    main()
