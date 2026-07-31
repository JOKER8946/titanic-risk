"""API contract tests. Run: pytest -q"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from api.app import app

client = TestClient(app)

VALID = {
    "Name": "Braund, Mr. Owen Harris", "Pclass": 3, "Sex": "male", "Age": 22.0,
    "SibSp": 1, "Parch": 0, "Fare": 7.25, "Embarked": "S",
    "Cabin": None, "Ticket": "A/5 21171",
}


def test_health():
    with TestClient(app) as c:
        r = c.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_predict_returns_valid_probability():
    with TestClient(app) as c:
        r = c.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["survival_probability"] <= 1.0
    assert body["decision"] in {"prioritise for rescue", "standard queue"}


def test_known_signal_direction():
    """First-class woman must score higher than third-class man. If this fails,
    the serialised preprocessing has drifted from training."""
    woman = {**VALID, "Name": "Allen, Mrs. Elisabeth", "Sex": "female",
             "Pclass": 1, "Fare": 71.3, "Cabin": "C85"}
    with TestClient(app) as c:
        a = c.post("/predict", json=woman).json()["survival_probability"]
        b = c.post("/predict", json=VALID).json()["survival_probability"]
    assert a > b


@pytest.mark.parametrize("bad", [
    {**VALID, "Age": 250},        # impossible age
    {**VALID, "Sex": "unknown"},  # outside the literal
    {**VALID, "Pclass": 7},       # invalid class
    {**VALID, "Fare": -10},       # negative fare
])
def test_pydantic_rejects_impossible_input(bad):
    with TestClient(app) as c:
        r = c.post("/predict", json=bad)
    assert r.status_code == 422


def test_batch():
    with TestClient(app) as c:
        r = c.post("/predict-batch", json=[VALID, VALID])
    assert r.status_code == 200
    assert r.json()["count"] == 2
