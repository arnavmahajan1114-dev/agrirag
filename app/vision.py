"""Leaf photo analysis.

Two back-ends:
1. CNN (optional): if `models/plant_disease.pt` (TorchScript) and
   `models/classes.json` exist and PyTorch is installed, it is used. Create them
   with `train/train_classifier.py`.
2. Colour heuristic (default, dependency-light): measures how much of the visible
   plant tissue is green / yellow / rust-orange / brown in HSV space. It is a
   *screening aid*, not a diagnosis, and the API labels it as such.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
_cnn = None
_cnn_checked = False


def _load_cnn():
    global _cnn, _cnn_checked
    if _cnn_checked:
        return _cnn
    _cnn_checked = True
    model_path, classes_path = MODEL_DIR / "plant_disease.pt", MODEL_DIR / "classes.json"
    if not (model_path.exists() and classes_path.exists()):
        return None
    try:
        import torch  # noqa: WPS433

        model = torch.jit.load(str(model_path), map_location="cpu").eval()
        classes = json.loads(classes_path.read_text(encoding="utf-8"))
        _cnn = (torch, model, classes)
    except Exception:  # torch missing or bad file -> fall back to heuristic
        _cnn = None
    return _cnn


def open_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Could not read the image. Please upload a JPG or PNG photo.") from exc


def _cnn_predict(img: Image.Image) -> dict | None:
    loaded = _load_cnn()
    if loaded is None:
        return None
    torch, model, classes = loaded
    arr = np.asarray(img.resize((224, 224)), dtype=np.float32) / 255.0
    arr = (arr - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].numpy()
    top = np.argsort(-probs)[:3]
    best = classes[int(top[0])]
    readable = best.replace("___", " ").replace("_", " ")
    return {
        "method": "cnn",
        "label": readable,
        "confidence": round(float(probs[top[0]]), 3),
        "top3": [{"label": classes[int(i)].replace("___", " ").replace("_", " "),
                  "p": round(float(probs[i]), 3)} for i in top],
        "query_hint": readable,
        "fractions": None,
    }


def _heuristic(img: Image.Image) -> dict:
    img = img.copy()
    img.thumbnail((256, 256))
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    plant = (s > 0.20) & (v > 0.15)
    n = int(plant.sum())
    total = h.size
    if n < 0.05 * total:
        return {
            "method": "color-heuristic", "label": "No clear leaf tissue detected",
            "confidence": 0.0, "top3": [], "query_hint": "", "fractions": None,
            "note": "Take a close, well-lit photo of a single leaf against a plain background.",
        }
    green = plant & (h >= 70) & (h <= 170)
    yellow = plant & (h >= 42) & (h < 70)
    rust = plant & (h >= 15) & (h < 42) & (v >= 0.55)
    brown = plant & (((h >= 10) & (h < 42) & (v < 0.55)) | (h < 10) | (h > 340))
    fr = {k: round(float(m.sum()) / n, 3) for k, m in
          [("green", green), ("yellow", yellow), ("rust", rust), ("brown", brown)]}

    scores = {
        "yellowing": fr["yellow"] * 1.0,
        "rust": fr["rust"] * 1.6,
        "necrosis": fr["brown"] * 1.3,
    }
    worst = max(scores, key=scores.get)
    if scores[worst] < 0.15 and fr["green"] >= 0.7:
        label, hint, conf = "Looks healthy (mostly green tissue)", "healthy leaf growth care", 0.6
    elif worst == "yellowing":
        label = "Yellowing (possible nutrient deficiency, waterlogging or yellow rust)"
        hint, conf = "yellow leaves yellowing nitrogen deficiency yellow rust stripes", min(0.9, 0.4 + fr["yellow"])
    elif worst == "rust":
        label = "Rust-coloured / orange patches (possible rust)"
        hint, conf = "rust orange pustules powder yellow rust brown rust leaf", min(0.9, 0.4 + fr["rust"])
    else:
        label = "Brown / dead patches (possible blight or leaf spot)"
        hint, conf = "brown spots blight leaf blight necrosis dry patches", min(0.9, 0.4 + fr["brown"])
    return {"method": "color-heuristic", "label": label, "confidence": round(conf, 2),
            "top3": [], "query_hint": hint, "fractions": fr}


def analyze_leaf_bytes(data: bytes) -> dict:
    img = open_image(data)
    return _cnn_predict(img) or _heuristic(img)
