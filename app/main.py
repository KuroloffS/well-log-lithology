"""FastAPI service: send well-log samples or a LAS file, get the lithology at every depth.

    uvicorn app.main:app --port 8000     # docs at http://localhost:8000/docs

Two models are loaded from MODELS_DIR (see lithology/predictor.py): requests with formation
tops (GROUP / FORMATION) use `with-tops`, everything else uses `logs-only`.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse

from app.schemas import DepthPrediction, WellRequest, WellResponse
from lithology import __version__
from lithology.features import CURVES
from lithology.labels import CODES, NAMES
from lithology.las_io import predictions_to_las, read_las
from lithology.predictor import Predictor

MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
STATE: dict = {}


def load_models() -> None:
    STATE["predictor"] = Predictor.load(MODELS_DIR)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_models()
    yield


app = FastAPI(
    title="Well-log Lithology API",
    version=__version__,
    description="Predicts rock type (12 FORCE 2020 lithology classes) along a borehole from wireline logs.",
    lifespan=lifespan,
)


def get_predictor() -> Predictor:
    predictor = STATE.get("predictor")
    if predictor is None or not predictor.models:
        raise HTTPException(503, f"No trained model in {MODELS_DIR}/. Run `make train-sample` or `make train` first.")
    return predictor


def run_prediction(df: pd.DataFrame, well: str, include_probabilities: bool) -> WellResponse:
    predictor = get_predictor()
    df = df.copy()
    df["WELL"] = well
    model_used, proba = predictor.predict_proba(df)
    classes = proba.argmax(axis=1)
    confidence = proba.max(axis=1)
    fractions = pd.Series(classes).map(lambda i: NAMES[i]).value_counts(normalize=True).round(4)
    rows = []
    for depth, cls, conf, p in zip(df["DEPTH_MD"].to_numpy(), classes, confidence, proba, strict=True):
        probabilities = None
        if include_probabilities:
            probabilities = {n: round(float(v), 4) for n, v in zip(NAMES, p, strict=True) if v >= 0.01}
        rows.append(
            DepthPrediction(
                DEPTH_MD=float(depth),
                lithology=NAMES[cls],
                code=CODES[cls],
                confidence=round(float(conf), 4),
                probabilities=probabilities,
            )
        )
    return WellResponse(
        well=well,
        n_samples=len(df),
        model_used=model_used,
        lithology_fractions=fractions.to_dict(),
        predictions=rows,
        curves_used=[c for c in CURVES if c in df.columns and df[c].notna().any()],
    )


@app.get("/health")
def health() -> dict:
    predictor = STATE.get("predictor")
    return {"status": "ok", "models_loaded": sorted(predictor.models) if predictor else []}


@app.get("/model")
def model_info() -> dict:
    predictor = get_predictor()
    keep = ["created_utc", "best_iteration", "smoothing_window", "train_wells", "validation", "lightgbm_version"]
    return {
        "classes": [{"index": i, "code": c, "name": n} for i, (c, n) in enumerate(zip(CODES, NAMES, strict=True))],
        "models": {
            name: {"n_features": len(m.feature_names), **{k: m.metadata.get(k) for k in keep}}
            for name, m in predictor.models.items()
        },
    }


@app.post("/predict", response_model=WellResponse, response_model_exclude_none=True)
def predict(request: WellRequest) -> WellResponse:
    df = pd.DataFrame([s.model_dump() for s in request.samples])
    if df["DEPTH_MD"].duplicated().any():
        raise HTTPException(422, "DEPTH_MD values must be unique within a well")
    return run_prediction(df, request.well, request.include_probabilities)


@app.post("/predict/las", response_model=WellResponse, response_model_exclude_none=True)
async def predict_las(
    file: Annotated[UploadFile, File(description="LAS 2.0 well-log file")],
    output: Annotated[str, Query(pattern="^(json|las|csv)$", description="json, or a las / csv file")] = "json",
):
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "LAS file is larger than 50 MB")
    try:
        df = read_las(content)
    except Exception as exc:  # lasio raises many exception types for malformed files
        raise HTTPException(422, f"Could not read LAS file: {exc}") from exc
    well = str(df["WELL"].iloc[0])
    response = run_prediction(df.drop(columns=["WELL"]), well, include_probabilities=False)
    if output == "json":
        return response
    depth = np.array([p.DEPTH_MD for p in response.predictions])
    classes = np.array([NAMES.index(p.lithology) for p in response.predictions])
    confidence = np.array([p.confidence for p in response.predictions])
    filename = Path(file.filename or "well").stem + "_lithology"
    if output == "las":
        text = predictions_to_las(depth, classes, confidence, well)
        headers = {"Content-Disposition": f'attachment; filename="{filename}.las"'}
        return PlainTextResponse(text, headers=headers)
    table = pd.DataFrame({"DEPTH_MD": depth, "lithology": [NAMES[c] for c in classes], "confidence": confidence})
    headers = {"Content-Disposition": f'attachment; filename="{filename}.csv"'}
    return PlainTextResponse(table.to_csv(index=False), headers=headers, media_type="text/csv")
