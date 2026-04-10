"""
HTTP API for the Flutter mobile app. Uses the same inference and enrichment logic as app.py.
Run: uvicorn api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import breed_core

app = FastAPI(title="Breed Detector API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PreprocessingMode = Literal["efficientnet", "scale_0_1", "raw_0_255"]
LabelsSource = Literal["auto", "labels.txt", "class_indices.json"]


@app.get("/health")
def health():
    return {
        "ok": True,
        "model_exists": breed_core.MODEL_PATH.exists(),
        "labels_exists": breed_core.LABELS_PATH.exists(),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    threshold: float = 0.75,
    top_k: int = 5,
    preprocessing: PreprocessingMode = "efficientnet",
    labels_source: LabelsSource = "auto",
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Expected an image file.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file.")

    top_k = max(3, min(10, int(top_k)))
    threshold = max(0.0, min(1.0, float(threshold)))

    result = breed_core.analyze_image_bytes(
        raw,
        threshold=threshold,
        top_k_n=top_k,
        preprocessing=preprocessing,
        labels_source=labels_source,
    )

    if not result.get("ok"):
        code = 503 if result.get("error") == "interpreter_unavailable" else 400
        raise HTTPException(status_code=code, detail=result)

    return result
