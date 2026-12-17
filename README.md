# Projet B – AI-Powered Review & Customer Experience Platform

TP Machine Learning – IPSSI, Mastère Développement, Data & IA (5e année)

**Auteurs** : Ryma Dinari, Amani Layouni, Karam Dhifi (détail dans [CONTRIBUTIONS.md](CONTRIBUTIONS.md))

## Objectif

Classer automatiquement des avis clients Amazon (en anglais) en **positif / négatif**, pour aider le service client à repérer vite les avis négatifs et à suivre la satisfaction. Le projet va de l'exploration des données (J1) jusqu'à une API et une interface web utilisables (J4).

⚠️ **Limites** :
- le modèle classe la **polarité** d'un avis, il ne détecte **pas** les faux avis ;
- il ne fonctionne que sur des avis **en anglais** ;
- il n'y a **pas de classe neutre** ;
- il se trompe sur les négations (« not bad ») et le sarcasme.

## Structure du dépôt

```
Machine-learning/
├── README.md
├── CONTRIBUTIONS.md              qui a fait quoi, jour par jour
├── note_methodologique.pdf       note de 6 pages (J4)
├── .gitignore
├── .github/workflows/tests.yml   lance pytest à chaque push (bonus A4.2)
├── Jour1/
│   ├── TP_J1_B.ipynb             exploration, préparation, premier modèle
│   ├── TP_PROJET_B_MACHINE_LEARNING.pdf   sujet
│   └── outputs/J1/               tableau_qualite.csv, dataset_clean.csv
├── Jour2/
│   ├── TP_J2_B.ipynb             comparaison des modèles, segmentation
│   └── outputs/J2/               tableau_comparatif.csv, segments.csv
├── Jour3/
│   ├── TP_J3_B.ipynb             validation croisée, test, MLP
│   ├── models/modele_optimise.joblib
│   └── outputs/J3/               comparaison_ml_dl.csv
└── Jour4/
    ├── app/                      API FastAPI + WebApp Streamlit + tests (voir Jour4/app/README.md)
    │   └── models/               model.joblib + model.json (fiche du modèle)
    ├── preuves_J4/               sortie pytest, recette de l'API, PSI, docker, mlflow, captures
    └── note_methodologique.md    source de la note
```

Chaque dossier `JourX/` a aussi un `data/processed/`, qui n'est pas sur Git (voir plus bas).

## Données

Le dossier `data/` n'est pas sur Git (trop volumineux). Il vient du kit donné par le formateur (`3_PROJET_B_REVIEWS/data/processed/`) :

- `projet_B/amazon_reviews_30k.csv` : 30 000 avis (15 000 positifs / 15 000 négatifs), tirés du dataset Hugging Face [fancyzhx/amazon_polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity) (licence Apache 2.0) ;
- `projet_C/daily_sales.csv` : CA journalier (UCI Online Retail). Il ne sert qu'à la régression du J1 (activité 1.5) et au bonus C3.2.

```bash
KIT=<chemin_du_kit>/3_PROJET_B_REVIEWS/data/processed
for j in Jour1 Jour2 Jour3 Jour4; do mkdir -p $j/data/processed && cp -r $KIT/projet_B $j/data/processed/; done
cp -r $KIT/projet_C Jour1/data/processed/
cp -r $KIT/projet_C Jour3/data/processed/
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\Activate.ps1
pip install numpy pandas scipy matplotlib seaborn scikit-learn jupyterlab ipykernel   # cahiers J1 à J3
pip install tensorflow joblib                                                        # J3 (réseau de neurones)
pip install -r Jour4/app/requirements.txt                                            # J4 (API, WebApp, tests)
```

## Lancer les cahiers (J1 à J3)

```bash
source .venv/bin/activate
jupyter lab
```

Ouvrir le cahier du jour (`Jour1/TP_J1_B.ipynb`, `Jour2/TP_J2_B.ipynb` ou `Jour3/TP_J3_B.ipynb`), puis faire `Kernel > Restart Kernel and Run All Cells`. Ça prend environ 1 min pour le J1, 2 min pour le J2 et 3 min pour le J3. Les fichiers de `outputs/` sont recréés à l'exécution.

## Lancer l'application (J4), dans l'ordre

Toutes les commandes se lancent depuis `Jour4/app/`, avec le venv activé.

```bash
cd Jour4/app
python train_model.py                  # 1. entraîne le modèle -> models/model.joblib + model.json (~10 s)
uvicorn api.main:app --reload          # 2. API (terminal 1) : doc interactive sur http://127.0.0.1:8000/docs
streamlit run webapp/app.py            # 3. WebApp (terminal 2) : http://localhost:8501
pytest -q                              # 4. tests (l'API n'a pas besoin d'être lancée)
```

Exemple de requête, avec la réponse réelle de notre API :

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"text": "Great product"}'
```
```json
{"sentiment":"positive","positive_probability":1.0,"model_version":"1.0.0","warnings":["prédiction peu fiable : texte de moins de 4 mots"]}
```

Les autres routes :
- `GET /health` : état du service ;
- `GET /model-info` : fiche du modèle ;
- `POST /predict_batch` : plusieurs avis d'un coup.

Avec Docker (bonus) : `cd Jour4/app && docker compose up --build`, puis `docker compose down --rmi local` pour tout arrêter et nettoyer.

## Performances du modèle en production

Modèle : TF-IDF (unigrammes + bigrammes, min_df = 3) + régression logistique (C = 8), avec un seuil à 0,5. Il est entraîné sur 24 000 avis et évalué **une seule fois** sur 6 000 avis de test.

| Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| 0,9028 | 0,9073 | 0,8973 | 0,9023 | 0,9653 |

L'intervalle de confiance à 95 % (bootstrap) de l'accuracy est [0,895 ; 0,910]. Tests : **13 passed** (`Jour4/preuves_J4/pytest.txt`).

## Résultats principaux du jour 1

- Découpage stratifié train / validation / test : 18 000 / 6 000 / 6 000 avis (50 % de positifs dans chaque)
- Démonstration de fuite : 67 967 termes du vocabulaire n'existeraient que grâce à la validation et au test si on faisait le fit TF-IDF sur tout le corpus
- Premier modèle (TF-IDF + régression logistique) sur la validation : **accuracy 0,888**, recall classe positive 0,892, contre 0,500 pour la référence naïve (Dummy)
- Régression sur daily_sales : la régression multiple fait à peine mieux que le naïf `lag_7` (MAE 13 704 £ contre 13 892 £) ; un découpage aléatoire donne un score trompeur (R² 0,50)

## Résultats principaux du jour 2

- Comparaison sur la validation (même pipeline TF-IDF, test jamais utilisé) : SVM linéaire 0,898 (AUC 0,964), régression logistique 0,895 (AUC 0,963), Naive Bayes 0,879, Dummy 0,500
- Courbe de complexité de la logistique : sous-apprentissage pour C ≤ 0,03, surapprentissage à partir de C ≈ 10, valeur retenue C = 4
- Modèle retenu : **régression logistique** (presque aussi bonne que le SVM, mais donne des probabilités et des coefficients lisibles)
- Segmentation K-Means (k = 6) en thèmes : Objets et appareils, Jeux et DVD, Livres, Musique (62 % de positifs), Produits (39 % de positifs), Films ; segments stables (ARI moyen 0,995)
- Analyse des erreurs : 627 erreurs sur 6 000, et parmi les 15 plus confiantes, 8 viennent d'étiquettes discutables

## Résultats principaux du jour 3

- Validation croisée 5 plis : SVM 0,903 ± 0,003, logistique 0,900 ± 0,003 (écart non significatif), Naive Bayes 0,880 ± 0,006
- Logistique optimisée par RandomizedSearchCV : C = 8, bigrammes, min_df = 3 ; seuil gardé à 0,5, avis ambigus (7,4 %) à faire relire
- **Test (ouvert une seule fois)** : accuracy 0,903 (IC 95 % bootstrap [0,895 ; 0,910]), precision 0,907, recall 0,897, AUC 0,965
- MLP Keras 5000-64-1 (320 129 paramètres, EarlyStopping) : 0,887 sur la validation, moins bien que la logistique (0,898) ; on garde la logistique
- Limites : négations (« not bad at all » → 0,04), sarcasme, avis neutres forcés dans une classe

## Résultats principaux du jour 4

- Script d'entraînement reproductible : on retrouve exactement les métriques du J3. Le pipeline complet (nettoyage + TF-IDF + modèle) est sauvegardé avec sa fiche `model.json`.
- API FastAPI :
  - contrat Pydantic : erreur 422 si le texte fait moins de 3 ou plus de 5 000 caractères, s'il est vide, s'il manque un champ ou s'il y a un champ en trop ;
  - 503 si le modèle est absent, 500 générique en cas d'erreur interne ;
  - avertissements « texte court » et « avis ambigu ».
- WebApp Streamlit qui appelle l'API, avec un message clair si l'API est arrêtée et les limites affichées en permanence.
- Bonus :
  - `/model-info`, `/predict_batch` et un journal des prédictions ;
  - PSI sur le nombre de mots : 0,049 avec de vrais avis (stable), 8,5 avec des titres seuls (dérive détectée) ;
  - Docker ;
  - GitHub Actions ;
  - MLflow (8 essais, le meilleur est C = 8, min_df = 3).

Python 3.12, scikit-learn 1.10, TensorFlow 2.22 / Keras 3.16, FastAPI 0.168, Streamlit 1.68, graine `SEED = 42`.
