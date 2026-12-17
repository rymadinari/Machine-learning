"""
Contrat d'entrée / sortie de l'API (Pydantic) — Jour 4, activité 4.2.

La validation est faite ICI, avant toute prédiction : types, bornes, valeurs autorisées.
Une requête invalide reçoit une réponse 422 détaillée au lieu d'une prédiction absurde.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# 4.2.a - contrat d'entrée : un texte entre 3 et 5000 caractères, pas que des espaces, aucun champ en plus


class PredictionInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",   # un champ inconnu (ex : label) -> 422
        json_schema_extra={"examples": [{"text": "Great product, works exactly as described. Fast delivery."}]},
    )
    text: str = Field(min_length=3, max_length=5000, description="Avis client en anglais (titre + contenu)")

    @field_validator("text")
    @classmethod
    def pas_vide(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("le texte ne peut pas être vide")
        return v


class PredictionOutput(BaseModel):
    """Réponse de POST /predict (fournie)."""
    sentiment: Literal["positive", "negative"]
    positive_probability: float
    model_version: str
    warnings: list[str] = []


class BatchInput(BaseModel):
    """C4.3 - plusieurs avis d'un coup."""
    model_config = ConfigDict(extra="forbid")
    items: list[PredictionInput] = Field(min_length=1, max_length=100)
