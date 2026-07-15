# Vehicle classifier models (Phase B)

Drop ONNX classifier weights here to activate make/model and/or body-style
recognition. Nothing here is required — with no model present the engine simply
skips classification (it never fabricates a make/model).

## What to put here

| File | Purpose | Activated by |
|------|---------|--------------|
| `makemodel.onnx` | make / model / year classifier (VMMRdb, US-market) | `AVAP_AI_MAKEMODEL_MODEL` |
| `makemodel_labels.json` | label per output index | `AVAP_AI_MAKEMODEL_LABELS` |
| `bodystyle.onnx` | body-style classifier (SUV/Sedan/Coupe/…) | `AVAP_AI_BODY_STYLE_MODEL` |
| `bodystyle_labels.json` | label per output index | `AVAP_AI_BODY_STYLE_LABELS` |
| `brand.onnx` | brand / make-from-logo classifier | `AVAP_AI_BRAND_MODEL` |
| `brand_labels.json` | make per output index | `AVAP_AI_BRAND_LABELS` |

The **brand** and **body-style** models are market-agnostic (logo + shape), so they
work where the fine make/model net fails on local vehicles. Build both from Stanford
Cars (one dataset embeds make + body in its class names):

```bash
.venv/Scripts/python.exe scripts/train_vehicle_classifiers.py   # MobileNetV3, CPU
```

Make/model and body-style are independent — provide either or both. See
`makemodel_labels.example.json` / `bodystyle_labels.example.json` for the format,
and copy them to the non-`.example` names alongside your `.onnx`.

## Model contract

- **Input:** one NCHW `float32` tensor, **RGB**, `INPUT`×`INPUT` (default 224),
  ImageNet mean `(0.485, 0.456, 0.406)` / std `(0.229, 0.224, 0.225)`.
- **Output:** one logits-or-probabilities vector over the label set (softmax is
  applied for you).
- **Labels:** a JSON list, index = output class. Make/model uses `Make|Model|Year`
  (year optional, e.g. `Toyota|Hilux`).

If a model differs (input size / normalisation), set `AVAP_AI_*_INPUT` and/or edit
`_preprocess()` in `app/services/ai/recognition/classifier.py` — that's the only seam.

## Getting the make/model weights

The weights are git-ignored (the ONNX is ~134 MB, over GitHub's 100 MB limit), so a
fresh clone has the labels + build script but not the `.onnx`. Two ways to get it:

```bash
# Fast path — fetch the prebuilt ONNX from the GitHub Release asset (onnxruntime only)
.venv/Scripts/python.exe scripts/build_makemodel_onnx.py

# Maintainer path — rebuild from the upstream checkpoint (needs torch + timm + onnx),
# then publish the asset so others can use the fast path
.venv/Scripts/python.exe scripts/build_makemodel_onnx.py --rebuild
```

The Release repo/tag default to `KiharaJ/gvision` @ `weights-v1`; override with
`GVISION_WEIGHTS_REPO` / `GVISION_WEIGHTS_TAG`. The script validates the model runs
and that its output dimension matches the label count.

## Activate

1. Get `makemodel.onnx` here (above) — or drop in your own model + `makemodel_labels.json`.
2. Ensure `.env` has the `AVAP_AI_MAKEMODEL_*` lines, with `INPUT=380` (see `.env.example`).
3. Restart the server.
4. Confirm: startup log shows `Classifier loaded: ./models/makemodel.onnx (N labels)`,
   and `build_recognizers()` includes `vehicle_classifier`.

> `.onnx`/`.pth` weights are git-ignored — distribute them via a GitHub Release
> asset (the build script fetches from there) rather than committing them.
