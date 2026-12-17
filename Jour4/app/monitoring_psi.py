"""
C4.2 - Surveillance de la dérive : PSI sur le nombre de mots des avis.

Compare la distribution du nombre de mots des avis d'entraînement (jeu de dev du J3)
à celle des avis reçus par l'API (journal logs/predictions.csv).

Usage (depuis app/) :
    python monitoring_psi.py                       # journal par défaut
    python monitoring_psi.py logs/autre_fichier.csv

Lecture : PSI < 0.1 stable ; entre 0.1 et 0.25 à surveiller ; > 0.25 dérive.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "data" / "processed").is_dir())
SEED = 42


def psi(reference: np.ndarray, actuel: np.ndarray, n_classes: int = 10) -> pd.DataFrame:
    # classes = déciles de la référence, comme ça chaque classe a ~10 % des avis d'entraînement
    bornes = np.unique(np.quantile(reference, np.linspace(0, 1, n_classes + 1)))
    bornes[0], bornes[-1] = -np.inf, np.inf
    p = np.histogram(reference, bornes)[0] / len(reference)
    q = np.histogram(actuel, bornes)[0] / len(actuel)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)   # éviter log(0)
    detail = pd.DataFrame({"classe": [f"{bornes[i]:.0f} - {bornes[i + 1]:.0f}" for i in range(len(p))],
                           "p_entrainement": p, "q_requetes": q})
    detail["contribution"] = (detail.p_entrainement - detail.q_requetes) * np.log(detail.p_entrainement / detail.q_requetes)
    return detail


def main() -> None:
    journal = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "logs" / "predictions.csv"
    if not journal.exists():
        sys.exit(f"pas de journal {journal} : envoyez d'abord des requêtes à l'API")

    df = pd.read_csv(ROOT / "data" / "processed" / "projet_B" / "amazon_reviews_30k.csv")
    X = df["title"].fillna("") + ". " + df["content"].fillna("")
    X_dev, _ = train_test_split(X, test_size=0.20, stratify=df["label"], random_state=SEED)   # le test n'est pas la référence
    ref = X_dev.str.split().str.len().to_numpy()

    req = pd.read_csv(journal)["n_mots"].to_numpy()
    detail = psi(ref, req)
    valeur = detail["contribution"].sum()
    verdict = "stable" if valeur < 0.1 else ("à surveiller" if valeur < 0.25 else "DÉRIVE")

    pd.options.display.float_format = "{:.3f}".format
    print(f"référence : {len(ref)} avis d'entraînement | requêtes : {len(req)} ({journal.name})")
    print(detail.to_string(index=False))
    print(f"PSI (nombre de mots) = {valeur:.3f} -> {verdict}")


if __name__ == "__main__":
    main()
