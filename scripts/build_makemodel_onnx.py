"""Fetch or build the make/model classifier ONNX so the Phase B classifier can
activate. The weights are git-ignored (too large for git), so this script is how a
machine gets them.

Two modes:

  (default)  FETCH the prebuilt ``makemodel.onnx`` from the GVision GitHub Release
             asset. Fast, needs only onnxruntime (already a runtime dep). Use this
             on deployment machines and fresh clones to activate the classifier.

  --rebuild  REBUILD from the upstream Jordo23/vehicle-classifier ``.pth`` (needs
             torch + timm + onnx, ~260 MB of downloads). Use this once, as a
             maintainer, to PRODUCE the asset — then publish it to a Release so
             everyone else can use the fast path (see the printed publish hint).

Labels (``makemodel_labels.json``) are committed to the repo, so only the ~134 MB
``.onnx`` needs fetching; if the labels are ever missing they're regenerated from
the committed ``class_mapping.csv``.

Config (env overrides):
  GVISION_WEIGHTS_REPO   GitHub repo holding the Release   (default KiharaJ/gvision)
  GVISION_WEIGHTS_TAG    Release tag holding the asset      (default weights-v1)

Source: https://huggingface.co/Jordo23/vehicle-classifier  (MIT license)
Caveat: VMMRdb is US-market — strong on universal Toyota/Nissan/Subaru/Honda,
light on Kenyan JDM imports (Probox, Vitz, Noah). Fine-tune for local accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import ssl
import urllib.request
from pathlib import Path

HF_BASE = "https://huggingface.co/Jordo23/vehicle-classifier/resolve/main/"
MODELS = Path(__file__).resolve().parent.parent / "models"
ONNX = MODELS / "makemodel.onnx"
LABELS = MODELS / "makemodel_labels.json"
CSV = MODELS / "class_mapping.csv"
INPUT_SIZE = 380

REPO = os.environ.get("GVISION_WEIGHTS_REPO", "KiharaJ/gvision")
TAG = os.environ.get("GVISION_WEIGHTS_TAG", "weights-v1")
RELEASE_BASE = f"https://github.com/{REPO}/releases/download/{TAG}/"


def _download(url: str, dst: Path, attempts: int = 6) -> None:
    """Download with retries — the upstream TLS can be flaky behind proxies."""
    last = None
    for i in range(1, attempts + 1):
        try:
            print(f"   [{i}/{attempts}] {url}")
            urllib.request.urlretrieve(url, dst)
            print(f"   saved {dst.name}  {dst.stat().st_size / 1e6:.1f} MB")
            return
        except (urllib.error.URLError, ssl.SSLError, ConnectionError) as exc:
            last = exc
    raise SystemExit(f"download failed after {attempts} attempts: {last}\n"
                     f"If the Release/asset doesn't exist yet, run with --rebuild "
                     f"(maintainer) then publish it — see the publish hint below.")


def ensure_labels() -> int:
    """Labels ship in git; regenerate from class_mapping.csv only if missing."""
    if LABELS.is_file():
        return len(json.load(open(LABELS, encoding="utf-8")))
    if not CSV.is_file():
        _download(HF_BASE + "class_mapping.csv", CSV)
    rows: dict[int, str] = {}
    with open(CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            i = int(r["global_class_id"])
            make = (r.get("make") or "").strip()
            model = (r.get("model") or "").strip()
            m = re.search(r"(19|20)\d{2}", r.get("class_name") or "")
            rows[i] = "|".join([make, model, m.group(0) if m else ""])
    labels = [rows[i] for i in range(max(rows) + 1)]
    json.dump(labels, open(LABELS, "w", encoding="utf-8"), ensure_ascii=False)
    return len(labels)


def validate(n_labels: int) -> None:
    """Load the ONNX and confirm it runs and its output matches the label count."""
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    out = sess.run(None, {name: np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), "float32")})[0].ravel()
    if out.shape[0] != n_labels:
        raise SystemExit(f"output dim {out.shape[0]} != {n_labels} labels — model/labels mismatch")
    print(f"   OK — {out.shape[0]} classes, runs on CPU")


def fetch_release() -> None:
    """Default: pull the prebuilt ONNX from the GitHub Release asset."""
    MODELS.mkdir(exist_ok=True)
    print("1) labels")
    n = ensure_labels()
    print(f"   {n} labels")
    print(f"2) fetch ONNX from Release {REPO}@{TAG}")
    if ONNX.is_file():
        print(f"   have {ONNX.name} — delete it to re-fetch")
    else:
        _download(RELEASE_BASE + "makemodel.onnx", ONNX)
    print("3) validate")
    validate(n)
    print("Done. Ensure AVAP_AI_MAKEMODEL_INPUT=380 and restart the server.")


def rebuild_from_pth() -> None:
    """Maintainer: rebuild the ONNX from the upstream .pth and emit labels."""
    import numpy as np
    import onnxruntime as ort
    import timm
    import torch

    MODELS.mkdir(exist_ok=True)
    print("1) fetch source checkpoint + labels")
    pth = MODELS / "vehicle_classifier.pth"
    if not pth.is_file():
        _download(HF_BASE + "vehicle_classifier.pth", pth)
    if not CSV.is_file():
        _download(HF_BASE + "class_mapping.csv", CSV)
    # Force-regenerate labels from the CSV so they stay in lockstep with the model.
    if LABELS.is_file():
        LABELS.unlink()
    n = ensure_labels()
    print(f"   {n} labels written")

    print("2) rebuild EfficientNet-B4 and export ONNX")
    ckpt = torch.load(pth, map_location="cpu", weights_only=False)
    model = timm.create_model("efficientnet_b4", pretrained=False, num_classes=ckpt["num_classes"])
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    torch.onnx.export(
        model, dummy, str(ONNX), dynamo=False,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
    )

    print("3) validate ONNX vs PyTorch parity")
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt = model(dummy).numpy().ravel()
    on = sess.run(None, {"input": dummy.numpy()})[0].ravel()
    assert int(pt.argmax()) == int(on.argmax()), "argmax mismatch"
    print(f"   OK — {on.shape[0]} classes, max|diff|={np.abs(pt - on).max():.2e}")
    print("\nPublish so others can use the fast path:")
    print(f"   gh release create {TAG} models/makemodel.onnx -R {REPO} \\")
    print(f"       -t 'Make/model weights' -n 'EfficientNet-B4 VMMRdb classifier (380px).'")
    print("   (or: gh release upload {TAG} models/makemodel.onnx -R {REPO} --clobber)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch or rebuild the make/model ONNX.")
    ap.add_argument("--rebuild", action="store_true",
                    help="rebuild from the upstream .pth (maintainer; needs torch+timm+onnx)")
    args = ap.parse_args()
    (rebuild_from_pth if args.rebuild else fetch_release)()


if __name__ == "__main__":
    main()
