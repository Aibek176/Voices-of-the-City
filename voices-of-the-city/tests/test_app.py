"""Offline tests: tiny TF-IDF model, no downloads."""
import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import app as api
from src.common import Encoder
from src.drift import check, psi
from src.stage3 import center, language_means
from src.train import build

TEXTS = ["the doctor treats the patient", "врач лечит пациента в больнице",
         "the team won the football match", "команда выиграла футбольный матч"] * 3


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    enc = Encoder("tfidf", TEXTS)
    model = build(enc(TEXTS), np.array(["health", "health", "sports", "sports"] * 3),
                  np.array(["en", "ru", "en", "ru"] * 3), 0.5)
    model.update(encoder=enc, version="test")
    path = tmp_path_factory.mktemp("m") / "model.joblib"
    joblib.dump(model, path)
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_PATH", str(path))
    api.model.cache_clear()
    yield TestClient(api.app)
    mp.undo()
    api.model.cache_clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "test"}


def test_predict(client):
    r = client.post("/predict", json={"text": "the doctor and the patient", "lang": "en"})
    assert r.status_code == 200
    assert r.json()["topic"] == "health"
    assert 0 <= r.json()["confidence"] <= 1


@pytest.mark.parametrize("body", [{}, {"text": "  "}, {"text": "x" * 2001},
                                  {"text": "hello there", "lang": "fr"},
                                  {"text": "hello there", "extra": 1}])
def test_validation(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_drift_detects_shift_only():
    rng = np.random.default_rng(0)
    a, b, c = rng.normal(0, 1, 2000), rng.normal(0, 1, 2000), rng.normal(1, 1, 2000)
    assert psi(a, b) < 0.1 < psi(a, c)
    assert not check({"s": a}, {"s": b})["s"]["alert"]
    assert check({"s": a}, {"s": c})["s"]["alert"]


def test_centering_removes_language_offset():
    x = np.array([[1.0, 0], [1, 0], [0, 1], [0, 1]])
    lang = np.array(["a", "a", "b", "b"])
    z = center(x, lang, language_means(x, lang), 1.0)
    np.testing.assert_allclose(z[0], z[2])
