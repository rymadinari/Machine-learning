"""
API REST de prédiction — Jour 4, activités 4.2 et 4.3.

Lancement (depuis le dossier app/, après python train_model.py) :
    uvicorn api.main:app --reload
Documentation interactive : http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import csv
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from .schemas import BatchInput, PredictionInput, PredictionOutput

BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "models" / "model.joblib"
META_PATH = BASE / "models" / "model.json"
LOG_DIR = BASE / "logs"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
log = logging.getLogger("api")

app = FastAPI(title="API — polarité d'un avis client (projet B)", version="1.0.0")

# Le modèle est chargé UNE fois au démarrage ; s'il est absent, l'API démarre quand même (/health le signale).
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {"model_version": "absent"}


@app.get("/health")
def health() -> dict:
    """Fourni : état du service."""
    return {"status": "ok", "model_loaded": model is not None, "model_version": meta.get("model_version")}


# 4.3.a - gestion des erreurs
SEUIL = meta.get("decision_threshold", 0.5)


def modele_disponible():
    """503 si le modèle n'est pas chargé (train_model.py pas encore lancé)."""
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé : lancez d'abord python train_model.py")
    return model


@app.exception_handler(Exception)
async def erreur_interne(request: Request, exc: Exception):
    # la trace complète reste dans les logs du serveur, le client ne reçoit qu'un message générique
    log.exception("erreur sur %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Erreur interne du serveur"})


def journaliser(texte: str, proba: float, sentiment: str) -> None:
    """C4.2 - on garde une trace de chaque prédiction (pour surveiller la dérive)."""
    chemin = Path(os.getenv("PREDICTION_LOG", LOG_DIR / "predictions.csv"))
    chemin.parent.mkdir(parents=True, exist_ok=True)
    nouveau = not chemin.exists()
    with open(chemin, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nouveau:
            w.writerow(["horodatage_utc", "n_caracteres", "n_mots", "texte", "positive_probability", "sentiment"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), len(texte), len(texte.split()),
                    texte[:500], round(proba, 4), sentiment])


def predire_un(texte: str) -> PredictionOutput:
    m = modele_disponible()
    proba = float(m.predict_proba([texte])[0, 1])          # le pipeline nettoie le texte lui-même
    sentiment = "positive" if proba >= SEUIL else "negative"

    # 4.2.c - avertissements métier
    avertissements = []
    if len(texte.split()) < 4:
        avertissements.append("prédiction peu fiable : texte de moins de 4 mots")
    if 0.4 <= proba <= 0.6:
        avertissements.append("avis ambigu : probabilité entre 0,4 et 0,6, à faire relire")

    try:
        journaliser(texte, proba, sentiment)
    except OSError:
        log.warning("impossible d'écrire le journal des prédictions")
    return PredictionOutput(sentiment=sentiment, positive_probability=round(proba, 4),
                            model_version=str(meta.get("model_version")), warnings=avertissements)


# 4.2.b
@app.post("/predict", response_model=PredictionOutput)
def predict(payload: PredictionInput) -> PredictionOutput:
    return predire_un(payload.text)


# C4.3 - prédiction par lot
@app.post("/predict_batch", response_model=list[PredictionOutput])
def predict_batch(payload: BatchInput) -> list[PredictionOutput]:
    return [predire_un(item.text) for item in payload.items]


# C4.1 - fiche du modèle
@app.get("/model-info")
def model_info() -> dict:
    modele_disponible()
    return meta
