"""Train a make (brand-from-logo) and a body-style classifier from Stanford Cars.

The 196 Stanford-Cars class names embed both the make and the body type
(e.g. "Volvo XC90 SUV 2007"), so one dataset trains BOTH. These are coarse tasks
(~49 makes, ~9 body types) vs the failed 8949-way model — far easier, so far more
confident, and shape/logo features generalise to non-US-market vehicles.

Outputs (consumed by app/services/ai/recognition/classifier.py, 224px ImageNet-norm):
  models/brand.onnx + models/brand_labels.json
  models/bodystyle.onnx + models/bodystyle_labels.json

CPU-friendly: MobileNetV3-small, ImageNet-pretrained, a few epochs, capped images.
Run: .venv/Scripts/python.exe scripts/train_vehicle_classifiers.py
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
CACHE = ROOT / "models" / "_scars_cache"
DATASET = "Donghyun99/Stanford-Cars"
N_TRAIN = int(os.environ.get("SCARS_N", "6000"))
IMG = int(os.environ.get("SCARS_IMG", "192"))
EPOCHS = int(os.environ.get("SCARS_EPOCHS", "8"))
BATCH = 32
BACKBONE = os.environ.get("SCARS_BACKBONE", "mobilenetv3_large_100")

# Makes that are two tokens in the class name.
_MULTIWORD = {"AM": "AM General", "Aston": "Aston Martin",
              "Land": "Land Rover", "Rolls": "Rolls-Royce"}
_BODY_WORDS = {"SUV", "Sedan", "Coupe", "Convertible", "Hatchback", "Wagon",
               "Minivan", "Van"}
_PICKUP = {"Cab", "Crew", "Regular", "Extended", "SuperCab", "Quad", "King"}


def make_of(name: str) -> str:
    toks = name.split()
    if toks[0] in _MULTIWORD:
        return _MULTIWORD[toks[0]]
    return toks[0]


def body_of(name: str) -> str | None:
    toks = set(name.split())
    for w in _BODY_WORDS:
        if w in toks:
            return w
    if toks & _PICKUP:
        return "Pickup"
    return None  # trim-level only (Type-S/ZR1/…) — excluded from body training


def prepare() -> tuple[list, list, list]:
    """Stream Stanford Cars, cache up to N_TRAIN resized JPEGs + a manifest."""
    from datasets import load_dataset

    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = CACHE / "manifest.json"
    ds_info = load_dataset(DATASET, split="train", streaming=True)
    names = ds_info.features["label"].names
    if manifest.is_file():
        rows = json.load(open(manifest, encoding="utf-8"))
        print(f"  cache hit: {len(rows)} images")
    else:
        from PIL import Image  # noqa: F401
        rows = []
        for i, ex in enumerate(ds_info):
            if len(rows) >= N_TRAIN:
                break
            name = names[ex["label"]]
            img = ex["image"].convert("RGB").resize((256, 256))
            fn = f"{len(rows):05d}.jpg"
            img.save(CACHE / fn, quality=88)
            rows.append({"file": fn, "make": make_of(name), "body": body_of(name)})
            if len(rows) % 500 == 0:
                print(f"  cached {len(rows)} / {N_TRAIN}")
        json.dump(rows, open(manifest, "w", encoding="utf-8"))
        print(f"  cached {len(rows)} images")
    makes = sorted({r["make"] for r in rows})
    bodies = sorted({r["body"] for r in rows if r["body"]})
    return rows, makes, bodies


class _Combined:
    """Placeholder — real nn.Module built inside train_head (needs torch import)."""


def extract_features(rows):
    """Run the frozen backbone over every cached image ONCE; cache the feature
    vectors. This is the expensive step on a weak CPU — done a single time."""
    import numpy as np
    import timm
    import torch
    import torchvision.transforms as T
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    cache = CACHE / f"feats_{BACKBONE}_{IMG}.npy"
    if cache.is_file():
        F = np.load(cache)
        print(f"  feature cache hit: {F.shape}")
        return F

    torch.set_num_threads(os.cpu_count() or 4)
    bb = timm.create_model(BACKBONE, pretrained=True, num_classes=0, global_pool="avg")
    bb.eval()
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    tf = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(mean, std)])

    class DS(Dataset):
        def __len__(self):
            return len(rows)
        def __getitem__(self, i):
            return tf(Image.open(CACHE / rows[i]["file"]).convert("RGB"))

    dl = DataLoader(DS(), batch_size=BATCH, num_workers=0)
    out = []
    n = 0
    with torch.no_grad():
        for xb in dl:
            out.append(bb(xb).numpy())
            n += xb.shape[0]
            if n % 800 < BATCH:
                print(f"   extracted {n}/{len(rows)}", flush=True)
    F = np.concatenate(out).astype("float32")
    np.save(cache, F)
    print(f"  features: {F.shape} (cached)")
    return F


def train_head(F, rows, classes, key, out_onnx, out_labels):
    """Train a small MLP head on cached features (fast — many epochs), then export
    a combined backbone+head ONNX that takes an image."""
    import random

    import numpy as np
    import timm
    import torch
    import torch.nn as nn

    torch.set_num_threads(os.cpu_count() or 4)
    idx = {c: i for i, c in enumerate(classes)}
    rec = [(i, idx[r[key]]) for i, r in enumerate(rows) if r.get(key)]
    random.Random(42).shuffle(rec)
    n_val = max(len(classes) * 4, int(len(rec) * 0.15))
    val, tr = rec[:n_val], rec[n_val:]
    Xtr = torch.tensor(F[[i for i, _ in tr]]); ytr = torch.tensor([y for _, y in tr])
    Xva = torch.tensor(F[[i for i, _ in val]]); yva = torch.tensor([y for _, y in val])
    print(f"  [{key}] train={len(tr)} val={len(val)} classes={len(classes)} dim={F.shape[1]}", flush=True)

    # Inverse-frequency class weights -> balances minority classes (e.g. Van).
    counts = torch.bincount(ytr, minlength=len(classes)).float()
    w = (counts.sum() / (counts + 1)).clamp(max=20.0)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    head = nn.Sequential(nn.Linear(F.shape[1], 256), nn.ReLU(), nn.Dropout(0.4),
                         nn.Linear(256, len(classes)))
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-3)
    n_ep = 60
    best_acc, best_state = -1.0, None
    for ep in range(n_ep):
        head.train()
        perm = torch.randperm(len(ytr))
        for i in range(0, len(ytr), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            lossf(head(Xtr[b]), ytr[b]).backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            acc = (head(Xva).argmax(1) == yva).float().mean().item()
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.clone() for k, v in head.state_dict().items()}
        if (ep + 1) % 15 == 0:
            print(f"  [{key}] epoch {ep + 1}/{n_ep} val_acc={acc:.3f} (best={best_acc:.3f})", flush=True)
    head.load_state_dict(best_state)
    head.eval()

    bb = timm.create_model(BACKBONE, pretrained=True, num_classes=0, global_pool="avg")
    bb.eval()

    class Combined(nn.Module):
        def __init__(self):
            super().__init__()
            self.bb, self.head = bb, head
        def forward(self, x):
            return self.head(self.bb(x))

    json.dump(classes, open(out_labels, "w", encoding="utf-8"), ensure_ascii=False)
    torch.onnx.export(Combined().eval(), torch.randn(1, 3, IMG, IMG), str(out_onnx),
                      dynamo=False, input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17)
    print(f"  [{key}] exported {out_onnx.name} best_val_acc={best_acc:.3f}", flush=True)


def main():
    print("1) prepare Stanford Cars")
    rows, makes, bodies = prepare()
    print(f"   makes={len(makes)} bodies={bodies}")
    print(f"2) extract features ({BACKBONE} @ {IMG}px, one-time)")
    F = extract_features(rows)
    print("3) train brand head (make-from-logo)")
    train_head(F, rows, makes, "make", MODELS / "brand.onnx", MODELS / "brand_labels.json")
    print("4) train body-style head")
    train_head(F, rows, bodies, "body", MODELS / "bodystyle.onnx", MODELS / "bodystyle_labels.json")
    print(f"Done. AVAP_AI_BRAND_INPUT / AVAP_AI_BODY_STYLE_INPUT = {IMG}; restart server.")


if __name__ == "__main__":
    main()
