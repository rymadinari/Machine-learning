# Projet B – AI-Powered Review & Customer Experience Platform

TP Machine Learning – IPSSI, Mastère Développement, Data & IA (5e année)

Groupe : Ryma Dinari, Amani Layouni, Karam Dhifi

## Objectif

Classer automatiquement des avis clients Amazon (en anglais) en **positif / négatif** pour aider le service client à repérer vite les avis négatifs et suivre la satisfaction.

⚠️ Limite importante : le modèle classe la **polarité** d'un avis, il ne détecte **pas** les faux avis.

## Structure du dépôt

```
Machine-learning/
├── README.md
├── CONTRIBUTIONS.md          qui a fait quoi
├── .gitignore
└── Jour1/
    ├── TP_J1_B.ipynb         cahier du jour 1 (exécuté)
    ├── TP_PROJET_B_MACHINE_LEARNING.pdf
    ├── data/processed/       données (non versionnées, voir plus bas)
    └── outputs/J1/
        ├── tableau_qualite.csv
        └── dataset_clean.csv
└── Jour2/
    ├── TP_J2_B.ipynb         cahier du jour 2 (exécuté)
    ├── data/processed/       mêmes données (non versionnées)
    └── outputs/J2/
        ├── tableau_comparatif.csv
        └── segments.csv
└── Jour3/
    ├── TP_J3_B.ipynb         cahier du jour 3 (exécuté)
    ├── data/processed/       mêmes données (non versionnées)
    ├── models/
    │   └── modele_optimise.joblib   modèle retenu (repris au jour 4)
    └── outputs/J3/
        └── comparaison_ml_dl.csv
```

## Données

Le dossier `data/` n'est pas sur Git (trop volumineux). Il vient du kit donné par le formateur (`3_PROJET_B_REVIEWS/data/processed/`).
Il faut copier ces deux dossiers dans `Jour1/data/processed/` :

- `projet_B/amazon_reviews_30k.csv` : 30 000 avis (15 000 positifs / 15 000 négatifs), tirés du dataset Hugging Face [fancyzhx/amazon_polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity) (licence Apache 2.0)
- `projet_C/daily_sales.csv` : CA journalier (dataset UCI Online Retail), utilisé pour les régressions de l'activité 1.5

Pour le jour 2, seul `projet_B` est nécessaire, à copier aussi dans `Jour2/data/processed/`. Pour le jour 3, il faut les deux (`projet_C` sert au bonus C3.2) dans `Jour3/data/processed/`.

```bash
mkdir -p Jour1/data/processed Jour2/data/processed Jour3/data/processed
cp -r <chemin_du_kit>/3_PROJET_B_REVIEWS/data/processed/projet_B Jour1/data/processed/
cp -r <chemin_du_kit>/3_PROJET_B_REVIEWS/data/processed/projet_C Jour1/data/processed/
cp -r <chemin_du_kit>/3_PROJET_B_REVIEWS/data/processed/projet_B Jour2/data/processed/
cp -r <chemin_du_kit>/3_PROJET_B_REVIEWS/data/processed/projet_B Jour3/data/processed/
cp -r <chemin_du_kit>/3_PROJET_B_REVIEWS/data/processed/projet_C Jour3/data/processed/
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\Activate.ps1
pip install numpy pandas scipy matplotlib seaborn scikit-learn jupyterlab ipykernel
pip install tensorflow joblib      # pour le jour 3 (réseau de neurones), environ 500 Mo
```

## Lancer le cahier

```bash
source .venv/bin/activate
jupyter lab
```

Ouvrir le cahier du jour (`Jour1/TP_J1_B.ipynb`, `Jour2/TP_J2_B.ipynb` ou `Jour3/TP_J3_B.ipynb`) puis `Kernel > Restart Kernel and Run All Cells` (environ 1 min pour le J1, 2 min pour le J2, 3 min pour le J3).
Les fichiers de `outputs/` sont recréés à l'exécution.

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

Python 3.12, scikit-learn 1.10, TensorFlow 2.22 / Keras 3.16, pandas 3.1, graine `SEED = 42`.
