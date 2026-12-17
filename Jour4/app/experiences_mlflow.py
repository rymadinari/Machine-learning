"""
A4.3 - Suivi d'expériences avec MLflow.

On rejoue la recherche du J3 sur quelques réglages (C et min_df) en validation croisée sur le jeu de dev,
et chaque essai est enregistré dans MLflow : paramètres, métriques et modèle.

Usage (depuis app/) :
    python experiences_mlflow.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db      # puis http://127.0.0.1:5000
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")   # pas d'envoi de stats d'usage

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from api.features import nettoyer

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "data" / "processed").is_dir())
SEED = 42

df = pd.read_csv(ROOT / "data" / "processed" / "projet_B" / "amazon_reviews_30k.csv")
X = df["title"].fillna("") + ". " + df["content"].fillna("")
X_dev, _, y_dev, _ = train_test_split(X, df["label"], test_size=0.20, stratify=df["label"], random_state=SEED)  # pas de test ici

mlflow.set_tracking_uri(f"sqlite:///{HERE / 'mlflow.db'}")
mlflow.set_experiment("projet_B_sentiment")
cv = StratifiedKFold(3, shuffle=True, random_state=SEED)

for C in [2, 4, 8, 16]:
    for min_df in [2, 3]:
        with mlflow.start_run(run_name=f"logreg_C{C}_mindf{min_df}"):
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(preprocessor=nettoyer, ngram_range=(1, 2), min_df=min_df, sublinear_tf=True)),
                ("model", LogisticRegression(C=C, max_iter=2000)),
            ])
            res = cross_validate(pipe, X_dev, y_dev, cv=cv, scoring=["accuracy", "f1", "roc_auc"], n_jobs=-1)
            mlflow.log_params({"C": C, "min_df": min_df, "ngram_range": "(1, 2)", "cv": 3, "seed": SEED})
            mlflow.log_metrics({"cv_accuracy": res["test_accuracy"].mean(), "cv_accuracy_std": res["test_accuracy"].std(),
                                "cv_f1": res["test_f1"].mean(), "cv_roc_auc": res["test_roc_auc"].mean(),
                                "fit_time_s": res["fit_time"].mean()})
            # nettoyer vient de notre module api.features, on l'autorise explicitement
            mlflow.sklearn.log_model(pipe.fit(X_dev, y_dev), name="modele", skops_trusted_types=["api.features.nettoyer"])
            print(f"C={C:<3} min_df={min_df}  accuracy CV = {res['test_accuracy'].mean():.4f} ± {res['test_accuracy'].std():.4f}")

runs = mlflow.search_runs(order_by=["metrics.cv_accuracy DESC"])
print("\nmeilleur essai :", runs.iloc[0]["tags.mlflow.runName"], "->", round(runs.iloc[0]["metrics.cv_accuracy"], 4))
