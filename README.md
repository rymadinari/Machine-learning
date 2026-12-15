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
```

## Données

Le dossier `data/` n'est pas sur Git (trop volumineux). Il vient du kit donné par le formateur (`3_PROJET_B_REVIEWS/data/processed/`).
Il faut copier ces deux dossiers dans `Jour1/data/processed/` :

- `projet_B/amazon_reviews_30k.csv` : 30 000 avis (15 000 positifs / 15 000 négatifs), tirés du dataset Hugging Face [fancyzhx/amazon_polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity) (licence Apache 2.0)
- `projet_C/daily_sales.csv` : CA journalier (dataset UCI Online Retail), utilisé pour les régressions de l'activité 1.5

```bash
mkdir -p Jour1/data/processed
cp -r <chemin_du_kit>/3_PROJET_B_REVIEWS/data/processed/projet_B Jour1/data/processed/
cp -r <chemin_du_kit>/3_PROJET_B_REVIEWS/data/processed/projet_C Jour1/data/processed/
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\Activate.ps1
pip install numpy pandas scipy matplotlib seaborn scikit-learn jupyterlab ipykernel
```

## Lancer le cahier

```bash
source .venv/bin/activate
jupyter lab
```

Ouvrir `Jour1/TP_J1_B.ipynb` puis `Kernel > Restart Kernel and Run All Cells` (environ 1 min).
Les fichiers de `outputs/J1/` sont recréés à l'exécution.

## Résultats principaux du jour 1

- Découpage stratifié train / validation / test : 18 000 / 6 000 / 6 000 avis (50 % de positifs dans chaque)
- Démonstration de fuite : 67 967 termes du vocabulaire n'existeraient que grâce à la validation et au test si on faisait le fit TF-IDF sur tout le corpus
- Premier modèle (TF-IDF + régression logistique) sur la validation : **accuracy 0,888**, recall classe positive 0,892, contre 0,500 pour la référence naïve (Dummy)
- Régression sur daily_sales : la régression multiple fait à peine mieux que le naïf `lag_7` (MAE 13 704 £ contre 13 892 £) ; un découpage aléatoire donne un score trompeur (R² 0,50)

Python 3.12, scikit-learn 1.10, pandas 3.1, graine `SEED = 42`.
