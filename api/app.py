"""Titanic survival-risk scoring API.

Local:  uvicorn api.app:app --reload
Docs :  http://127.0.0.1:8000/docs
"""
import json
import sys
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.features import build_features

MODEL_PATH = ROOT / "models" / "model.pkl"
META_PATH = ROOT / "models" / "metadata.json"

app = FastAPI(
    title="Titanic Survival Risk API",
    description="Scores passenger survival probability for rescue prioritisation. "
                "The whole sklearn Pipeline is serialised, so inference preprocessing "
                "is byte-identical to training preprocessing.",
    version="1.0.0",
)

_bundle = None
_meta = {}


@app.on_event("startup")
def load_model():
    global _bundle, _meta
    if not MODEL_PATH.exists():
        raise RuntimeError(f"{MODEL_PATH} missing - run `python src/train.py` first")
    _bundle = joblib.load(MODEL_PATH)
    if META_PATH.exists():
        _meta = json.loads(META_PATH.read_text())


class Passenger(BaseModel):
    """Raw manifest fields. Pydantic rejects impossible values before the model sees them."""
    Name: str = Field(..., examples=["Braund, Mr. Owen Harris"],
                      description="Used for title extraction (Mr/Mrs/Miss/Master)")
    Pclass: Literal[1, 2, 3] = Field(..., description="Ticket class")
    Sex: Literal["male", "female"]
    Age: float | None = Field(None, ge=0, le=100)
    SibSp: int = Field(0, ge=0, le=20)
    Parch: int = Field(0, ge=0, le=20)
    Fare: float | None = Field(None, ge=0, le=1000)
    Embarked: Literal["S", "C", "Q"] | None = None
    Cabin: str | None = None
    Ticket: str = Field("UNKNOWN")


class Prediction(BaseModel):
    survival_probability: float
    risk_band: str
    decision: str
    threshold_used: float
    model_name: str
    model_version: str


def _band(p: float) -> str:
    if p < 0.25:
        return "critical"
    if p < 0.55:
        return "elevated"
    return "likely to survive"


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _bundle is not None}


@app.get("/model-info")
def model_info():
    if not _meta:
        raise HTTPException(404, "metadata.json not found")
    return _meta


@app.post("/predict", response_model=Prediction)
def predict(p: Passenger):
    df = pd.DataFrame([p.model_dump()])
    X = build_features(df, _bundle["ticket_counts"])
    proba = float(_bundle["pipeline"].predict_proba(X)[0][1])
    thr = _bundle["threshold"]
    return Prediction(
        survival_probability=round(proba, 4),
        risk_band=_band(proba),
        decision="prioritise for rescue" if proba < thr else "standard queue",
        threshold_used=thr,
        model_name=_bundle["model_name"],
        model_version=_bundle["version"],
    )


@app.post("/predict-batch")
def predict_batch(passengers: list[Passenger]):
    if not passengers:
        raise HTTPException(400, "empty batch")
    df = pd.DataFrame([p.model_dump() for p in passengers])
    X = build_features(df, _bundle["ticket_counts"])
    probas = _bundle["pipeline"].predict_proba(X)[:, 1]
    thr = _bundle["threshold"]
    return {
        "count": len(probas),
        "threshold_used": thr,
        "results": [
            {"survival_probability": round(float(v), 4),
             "risk_band": _band(float(v)),
             "decision": "prioritise for rescue" if v < thr else "standard queue"}
            for v in probas
        ],
    }
