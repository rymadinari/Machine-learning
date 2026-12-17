# Contributions

Groupe : **Ryma Dinari**, **Amani Layouni**, **Karam Dhifi**


## Jour 1 – Comprendre, explorer et préparer les données

| Étapes | Contenu | Qui |
|---|---|---|
| 1.1.a à 1.1.e | Problématique métier : décideur, type de problème, cible, coût des erreurs, limites | Ryma Dinari |
| 1.2.a à 1.2.f | Chargement et qualification des données, contrôles qualité, `tableau_qualite.csv` | Ryma Dinari |
| 1.3.a à 1.3.f | Analyse exploratoire : graphiques, fonction `nettoyer`, mots vides, TF-IDF + chi2, règle IQR, synthèse | Amani Layouni |
| 1.4.a à 1.4.e | Séparation train / val / test, TF-IDF sur le train, démonstration de la fuite, `dataset_clean.csv` | Karam Dhifi |
| 1.5.a à 1.5.e | Régressions sur daily_sales, référence naïve, découpage aléatoire, premier modèle logistique vs Dummy | Karam Dhifi |
| Questions de recul | Rédaction des 5 réponses | les trois ensemble |
| C1.1 (bonus) | Polynômes du temps et LASSO | Karam Dhifi |
| C1.2 (bonus) | Imputation simulée | Ryma Dinari |
| A1.1 (avancé) | Rapport qualité automatisé | Ryma Dinari |
| A1.2 (avancé) | Les négations (bigrammes "not ...", effet de min_df) | Amani Layouni |


## Jour 2 – Entraîner, comparer et choisir des algorithmes

| Étapes | Contenu | Qui |
|---|---|---|
| 2.1.a à 2.1.d | Protocole, fonction `evaluer`, référence naïve, choix de la métrique | Karam Dhifi |
| 2.2.a à 2.2.c | Naive Bayes, régression logistique, SVM linéaire, lecture du tableau | Karam Dhifi |
| 2.3.a à 2.3.c | Export du tableau comparatif, courbe de complexité, diagnostic sous/surapprentissage | Karam Dhifi |
| 2.4.a à 2.4.f | Segmentation : TF-IDF + SVD, choix de k, profils, noms et actions, comparaison avec Ward, `segments.csv` | Amani Layouni |
| 2.5.a et 2.5.b | Interprétation des coefficients, justification du modèle retenu | Ryma Dinari |
| Questions de recul | Rédaction des 5 réponses | les trois ensemble |
| C2.1 (bonus) | Analyse des 15 erreurs les plus confiantes | Ryma Dinari |
| C2.2 (bonus) | ComplementNB | Ryma Dinari |
| A2.1 (avancé) | N-grammes de caractères | Karam Dhifi |
| A2.2 (avancé) | Stabilité des segments (ARI) | Amani Layouni |


## Jour 3 – Évaluer, optimiser et construire un réseau de neurones

| Étapes | Contenu | Qui |
|---|---|---|
| 3.1.a à 3.1.c | Jeu de développement, validation croisée des 3 modèles, significativité des écarts | Ryma Dinari |
| 3.2.a à 3.2.c | RandomizedSearchCV, probabilités hors-échantillon, courbes selon le seuil, règle métier | Ryma Dinari |
| 3.3.a à 3.3.g | Évaluation finale sur le test : confusion et métriques à la main, ROC, phrases difficiles, bootstrap, courbe d'apprentissage, sauvegarde du modèle | Karam Dhifi |
| 3.4.a à 3.4.e | MLP Keras : entrées, architecture et paramètres, EarlyStopping, courbes, évaluation | Amani Layouni |
| 3.5.a à 3.5.c | Diagnostic du réseau (réseau surdimensionné, taille de batch) | Amani Layouni |
| 3.6.a et 3.6.b | Tableau comparatif ML / DL, analyse des performances et des limites | les trois ensemble |
| Questions de recul | Rédaction des 5 réponses | les trois ensemble |
| C3.1 (bonus) | Les avis ambigus | Ryma Dinari |
| C3.2 (bonus) | Descente de gradient à la main | Karam Dhifi |
| A3.1 (avancé) | Perceptron en NumPy (ET / XOR) | Karam Dhifi |
| A3.2 (avancé) | Modèle Keras de bout en bout (TextVectorization) | Amani Layouni |


## Jour 4 – Industrialiser : API, WebApp, tests et MLOps

| Étapes | Contenu | Qui |
|---|---|---|
| 4.1.a à 4.1.f | `train_model.py` : découpage du J3, pipeline complet, sauvegarde et fiche `model.json` | Karam Dhifi |
| 4.2.a à 4.2.c | Contrat Pydantic, `POST /predict`, avertissements métier | Ryma Dinari |
| 4.3.a et 4.3.b | Gestion des erreurs (503, 500), recette dans `/docs` et captures | Ryma Dinari |
| 4.4.a à 4.4.d | Interface Streamlit, gestion des erreurs, limites affichées | Amani Layouni |
| 4.5.a à 4.5.f | Tests pytest de l'API et test de l'interface (AppTest) | Karam Dhifi |
| 4.6.a | README et instructions de lancement | Amani Layouni |
| 4.6.b et 4.6.c | Note méthodologique et réflexion MLOps | les trois ensemble |
| Questions de recul | Réponses dans la note | les trois ensemble |
| C4.1 et C4.3 (bonus) | `GET /model-info`, `POST /predict_batch` | Ryma Dinari |
| C4.2 (bonus) | Journal des prédictions et PSI | Karam Dhifi |
| A4.1 (avancé) | Docker compose | Amani Layouni |
| A4.2 (avancé) | GitHub Actions | Karam Dhifi |
| A4.3 (avancé) | Suivi des essais avec MLflow | Amani Layouni |
