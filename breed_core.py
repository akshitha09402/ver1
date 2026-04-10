"""
Shared breed-detector logic used by Streamlit (app.py) and the mobile API (api.py).
"""
from __future__ import annotations

import io
import json
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageOps

MODEL_PATH = Path("models/breed_model.tflite")
LABELS_PATH = Path("models/labels.txt")
CLASS_INDICES_PATH = Path("models/class_indices.json")
IMG_SIZE = 192

_interpreter_bundle: tuple[Any, Any, Any] | None = None


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float


def _load_labels(path: Path) -> list[str]:
    labels = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not labels:
        raise ValueError("labels.txt is empty.")
    return labels


def _load_labels_from_class_indices(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError("class_indices.json must be a non-empty JSON object.")

    items: list[tuple[str, int]] = []
    for k, v in data.items():
        if not isinstance(k, str) or not isinstance(v, int):
            raise ValueError("class_indices.json must map strings to integers.")
        items.append((k, v))

    max_idx = max(v for _, v in items)
    labels = [""] * (max_idx + 1)
    for name, idx in items:
        if idx < 0 or idx >= len(labels):
            raise ValueError("class_indices.json contains out-of-range index values.")
        if labels[idx]:
            raise ValueError(f"Duplicate index {idx} in class_indices.json.")
        labels[idx] = name

    if any(not x for x in labels):
        raise ValueError("class_indices.json indices must be contiguous starting at 0.")
    return labels


def _load_interpreter(model_path: Path):
    interpreter = None
    errors: list[str] = []

    try:
        from ai_edge_litert.interpreter import Interpreter as LiteRtInterpreter

        interpreter = LiteRtInterpreter(model_path=str(model_path))
    except Exception as e:
        errors.append(f"ai-edge-litert: {e}")

    if interpreter is None:
        try:
            from tflite_runtime.interpreter import Interpreter as TFLiteRuntimeInterpreter

            interpreter = TFLiteRuntimeInterpreter(model_path=str(model_path))
        except Exception as e:
            errors.append(f"tflite-runtime: {e}")

    if interpreter is None:
        try:
            import tensorflow as tf  # type: ignore

            interpreter = tf.lite.Interpreter(model_path=str(model_path))
        except Exception as e:
            errors.append(f"tensorflow: {e}")

    if interpreter is None:
        raise RuntimeError(
            "No compatible TFLite interpreter found. Install one of: "
            "`ai-edge-litert`, `tflite-runtime`, or `tensorflow`.\n"
            + "\n".join(errors)
        )

    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    return interpreter, input_details, output_details


def get_interpreter_bundle():
    global _interpreter_bundle
    if _interpreter_bundle is None:
        _interpreter_bundle = _load_interpreter(MODEL_PATH)
    return _interpreter_bundle


def reset_interpreter_cache() -> None:
    """Test hook or reload scenarios."""
    global _interpreter_bundle
    _interpreter_bundle = None


def resolve_labels(labels_source: str) -> list[str]:
    if labels_source == "labels.txt":
        return _load_labels(LABELS_PATH)
    if labels_source == "class_indices.json":
        return _load_labels_from_class_indices(CLASS_INDICES_PATH)
    if CLASS_INDICES_PATH.exists():
        return _load_labels_from_class_indices(CLASS_INDICES_PATH)
    return _load_labels(LABELS_PATH)


def preprocess_image(image: Image.Image, preprocessing: str) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = np.array(image, dtype=np.float32)
    x = np.expand_dims(x, axis=0)

    if preprocessing == "efficientnet":
        pass
    elif preprocessing == "scale_0_1":
        x = x / 255.0
    elif preprocessing == "raw_0_255":
        pass
    else:
        raise ValueError("Unknown preprocessing option.")

    return x


def predict(interpreter, input_details, output_details, x: np.ndarray) -> np.ndarray:
    input_dtype = input_details[0]["dtype"]
    if x.dtype != input_dtype:
        x = x.astype(input_dtype)

    interpreter.set_tensor(input_details[0]["index"], x)
    interpreter.invoke()
    y = interpreter.get_tensor(output_details[0]["index"])
    y = np.squeeze(y)
    return y


def top_k(probs: np.ndarray, labels: list[str], k: int) -> list[Prediction]:
    k = max(1, min(int(k), len(labels)))
    idxs = np.argsort(probs)[::-1][:k]
    return [Prediction(labels[i], float(probs[i])) for i in idxs]


def wikipedia_summary(title: str) -> dict:
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title)}"
    r = requests.get(url, timeout=10, headers={"User-Agent": "breed-detector-streamlit/1.0"})
    if r.status_code != 200:
        return {"ok": False, "status_code": r.status_code}
    data = r.json()
    return {
        "ok": True,
        "title": data.get("title"),
        "extract": data.get("extract"),
        "content_urls": data.get("content_urls", {}),
    }


def google_search_link(query: str) -> str:
    return f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}"


def feed_items_from_google(breed_label: str) -> dict:
    breed_name = breed_label.replace("_", " ").strip()
    query = f"best feed for {breed_name} cattle buffalo breed"
    url = google_search_link(query)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/122.0.0.0 Safari/537.36"
        )
    }

    keyword_map = {
        "Green fodder (Napier/Berseem/Lucerne)": ["green fodder", "napier", "berseem", "lucerne", "alfalfa"],
        "Dry fodder (hay/straw)": ["dry fodder", "hay", "straw"],
        "Silage (maize/sorghum)": ["silage", "maize silage", "corn silage", "sorghum silage"],
        "Concentrate mix (grains + oil cake)": ["concentrate", "grain", "maize", "barley", "oil cake", "cottonseed cake"],
        "Mineral mixture": ["mineral mixture", "mineral mix"],
        "Salt": ["salt", "lick salt"],
        "Clean drinking water": ["water", "clean water", "fresh water"],
    }

    try:
        r = requests.get(url, timeout=10, headers=headers)
        if r.status_code != 200:
            return {"ok": False, "items": [], "query": query, "status": r.status_code}

        html = re.sub(r"<[^>]+>", " ", r.text).lower()
        html = re.sub(r"\s+", " ", html)

        found_items: list[str] = []
        for item_name, keys in keyword_map.items():
            if any(k in html for k in keys):
                found_items.append(item_name)

        return {"ok": True, "items": found_items, "query": query, "status": 200}
    except requests.RequestException:
        return {"ok": False, "items": [], "query": query, "status": None}


GENERIC_FEED_ITEMS = [
    "Green fodder (Napier/Berseem/Lucerne)",
    "Dry fodder (hay/straw)",
    "Silage (maize/sorghum)",
    "Concentrate mix (grains + oil cake)",
    "Mineral mixture + salt",
    "Clean drinking water",
]


def analyze_image_bytes(
    raw_bytes: bytes,
    *,
    threshold: float = 0.75,
    top_k_n: int = 5,
    preprocessing: str = "efficientnet",
    labels_source: str = "auto",
) -> dict[str, Any]:
    """
    Run the same pipeline as the Streamlit app and return JSON-friendly results.
    """
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        return {
            "ok": False,
            "error": "missing_model_files",
            "detail": f"Need {MODEL_PATH.as_posix()} and {LABELS_PATH.as_posix()}",
        }

    try:
        labels = resolve_labels(labels_source)
    except Exception as e:
        return {"ok": False, "error": "labels_load_failed", "detail": str(e)}

    try:
        interpreter, input_details, output_details = get_interpreter_bundle()
    except Exception as e:
        return {"ok": False, "error": "interpreter_unavailable", "detail": str(e)}

    try:
        image = Image.open(io.BytesIO(raw_bytes))
    except Exception as e:
        return {"ok": False, "error": "invalid_image", "detail": str(e)}

    x = preprocess_image(image, preprocessing=preprocessing)
    probs = predict(interpreter, input_details, output_details, x)

    if probs.ndim != 1 or probs.shape[0] != len(labels):
        return {
            "ok": False,
            "error": "shape_mismatch",
            "detail": f"Model output shape {tuple(probs.shape)} vs labels count {len(labels)}",
        }

    top = top_k(probs, labels, k=top_k_n)
    best = top[0]
    low_confidence = best.confidence < threshold

    feed = feed_items_from_google(best.label)
    if feed.get("ok") and feed.get("items"):
        feed_items_display = list(feed["items"])
        feed_used_generic = False
    else:
        feed_items_display = list(GENERIC_FEED_ITEMS)
        feed_used_generic = True

    wiki = wikipedia_summary(best.label.replace("_", " "))

    return {
        "ok": True,
        "prediction": {"label": best.label, "confidence": best.confidence},
        "low_confidence": low_confidence,
        "threshold": threshold,
        "top_predictions": [{"label": p.label, "confidence": p.confidence} for p in top],
        "feed": {
            "ok": bool(feed.get("ok")),
            "items": feed.get("items") or [],
            "query": feed.get("query", ""),
            "status": feed.get("status"),
            "used_generic_fallback": feed_used_generic,
        },
        "feed_items_display": feed_items_display,
        "google_feed_search_url": google_search_link(feed["query"]),
        "wiki": wiki,
        "preprocessing": preprocessing,
        "labels_source": labels_source,
    }
