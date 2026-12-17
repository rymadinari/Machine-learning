"""
Tests automatisés de l'API — Jour 4, activité 4.5.

Lancement (depuis app/, après python train_model.py) :
    pytest -q
TestClient appelle l'API sans lancer de serveur.
"""
from __future__ import annotations

import os
import tempfile

import pytest
from fastapi.testclient import TestClient

# les prédictions des tests ne doivent pas polluer le vrai journal logs/predictions.csv
os.environ["PREDICTION_LOG"] = os.path.join(tempfile.mkdtemp(), "predictions_tests.csv")

from api.main import app, model

client = TestClient(app)
avec_modele = pytest.mark.skipif(model is None, reason="modèle absent : lancez python train_model.py")

EXEMPLE = {"text": "Great product, works exactly as described. Fast delivery."}


def test_health():
    """Fourni."""
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


# 4.5.a
@avec_modele
def test_prediction_valide():
    r = client.post("/predict", json=EXEMPLE)
    assert r.status_code == 200
    rep = r.json()
    assert set(rep) == {"sentiment", "positive_probability", "model_version", "warnings"}
    assert rep["sentiment"] in {"positive", "negative"}
    assert 0 <= rep["positive_probability"] <= 1


# 4.5.b - trop court, trop long, que des espaces
@pytest.mark.parametrize("texte", ["ok", "a" * 5001, "      "])
def test_hors_bornes(texte):
    r = client.post("/predict", json={"text": texte})
    assert r.status_code == 422


# 4.5.c
def test_champ_manquant():
    r = client.post("/predict", json={})
    assert r.status_code == 422
    assert r.json()["detail"][0]["type"] == "missing"


# 4.5.d
def test_champ_en_trop():
    r = client.post("/predict", json={**EXEMPLE, "label": 1})
    assert r.status_code == 422
    assert r.json()["detail"][0]["type"] == "extra_forbidden"


# 4.5.e - cohérence métier
@avec_modele
@pytest.mark.parametrize("texte, attendu", [
    ("Absolutely love it, best purchase I have made this year. Highly recommend!", "positive"),
    ("Terrible quality, it broke after two days. Waste of money, do not buy.", "negative"),
])
def test_coherence(texte, attendu):
    r = client.post("/predict", json={"text": texte})
    assert r.json()["sentiment"] == attendu


@avec_modele
def test_avertissement_un_mot():
    r = client.post("/predict", json={"text": "Excellent"})
    assert r.status_code == 200
    assert any("peu fiable" in w for w in r.json()["warnings"])


# bonus C4.1 et C4.3
@avec_modele
def test_model_info():
    r = client.get("/model-info")
    assert r.status_code == 200
    assert r.json()["test_metrics"]["accuracy"] > 0.85


@avec_modele
def test_predict_batch():
    r = client.post("/predict_batch", json={"items": [EXEMPLE, {"text": "Do not buy this, awful."}]})
    assert r.status_code == 200
    assert [p["sentiment"] for p in r.json()] == ["positive", "negative"]
