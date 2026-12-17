# Application — Jour 4

API de prédiction de la polarité d'un avis (FastAPI) + interface (Streamlit) + tests (pytest).

```text
app/
├── train_model.py         4.1  entraîne et sauvegarde le pipeline complet -> models/model.joblib + model.json
├── api/
│   ├── features.py             fonction nettoyer (partagée par l'entraînement et l'API)
│   ├── schemas.py         4.2.a contrat d'entrée Pydantic (+ BatchInput pour C4.3)
│   └── main.py            4.2-4.3 /health, POST /predict, erreurs ; bonus /model-info, /predict_batch, journal
├── webapp/app.py          4.4  interface Streamlit qui APPELLE l'API
├── tests/                 4.5  test_api.py + test_webapp.py (bonus 4.5.f)
├── monitoring_psi.py      C4.2 PSI sur le nombre de mots (entraînement vs requêtes reçues)
├── experiences_mlflow.py  A4.3 suivi des essais dans MLflow
├── models/                     model.joblib + model.json
├── logs/                       journal des prédictions (non versionné)
└── Dockerfile, docker-compose.yml   A4.1
```

## Commandes (depuis ce dossier `app/`, venv activé)

```bash
python train_model.py                                    # 1. entraîner -> models/
python -c "import joblib; print(type(joblib.load('models/model.joblib')))"   # 2. rechargement
uvicorn api.main:app --reload                            # 3. API : http://127.0.0.1:8000/docs
streamlit run webapp/app.py                              # 4. WebApp (2e terminal) : http://localhost:8501
pytest -q                                                # 5. tests (13 passed)
python monitoring_psi.py                                 # bonus : PSI sur les requêtes reçues
```

Docker : `docker compose up --build` (WebApp sur :8501, API sur :8000), puis `docker compose down --rmi local`.
