# Note méthodologique — Projet B : polarité des avis clients

**IPSSI — TP Machine Learning** · Groupe : Ryma Dinari, Amani Layouni, Karam Dhifi

---

## 1. Contexte et problématique

Une plateforme e-commerce reçoit chaque jour des milliers d'avis. La **direction de l'expérience client** veut repérer vite les avis négatifs pour les traiter en priorité (répondre, recontacter le client), et suivre la satisfaction dans le temps.

- **Question de ML** : quelle est la probabilité qu'un avis soit positif, à partir de son texte (titre + contenu) ?
- **Type de problème** : apprentissage supervisé, classification binaire, parce qu'on a une cible connue pour chaque avis.
- **Cible** : `label`, avec 0 = négatif (1-2 étoiles) et 1 = positif (4-5 étoiles). Il n'y a pas d'avis 3 étoiles, donc pas de classe neutre.
- **Coût des erreurs** :
  - rater un avis négatif (il est classé positif), c'est un client mécontent qui n'a pas de réponse ;
  - classer un avis positif en négatif, c'est juste du temps perdu pour le service client.

  Les deux coûts restent du même ordre et les classes sont équilibrées, donc on a pris l'**accuracy** comme métrique principale, en suivant aussi le F1, la ROC AUC et le recall.
- **Ce qu'on ne fait pas** : le modèle classe la **polarité**, il **ne détecte pas les faux avis**. Un faux avis peut être positif ou négatif, et le dataset n'a aucune information sur l'authenticité.

## 2. Données

| | |
|---|---|
| Source | Hugging Face `fancyzhx/amazon_polarity` (Zhang, Zhao, LeCun, 2015), licence Apache 2.0 |
| URL | https://huggingface.co/datasets/fancyzhx/amazon_polarity |
| Fichier | `data/processed/projet_B/amazon_reviews_30k.csv` : échantillon stratifié de 30 000 avis (15 000 / 15 000), tiré du split test |
| Granularité | une ligne = un avis (`label`, `title`, `content`) |

**Qualité (J1)** :
- 2 titres manquants, remplacés par une chaîne vide ;
- 0 doublon et 0 texte vide ;
- 7 avis de moins de 10 mots, et 5 avis au-dessus du seuil IQR (199 mots), qu'on a gardés.

Les avis négatifs sont un peu plus longs (420 caractères contre 390 en moyenne).

**Préparation** :
- on crée la variable dérivée `text` = titre + « . » + contenu ;
- on la nettoie avec la fonction `nettoyer` : minuscules, URL retirées, ponctuation retirée, mais **les mots vides et les négations sont gardés** (« not » est le mot le plus négatif du modèle) ;
- on découpe en **train / validation / test = 18 000 / 6 000 / 6 000**, avec un découpage stratifié et la graine 42.

On a montré qu'un TF-IDF appris sur tout le corpus ajoutait 67 967 termes venant de la validation et du test : c'est une fuite. Le vectoriseur est donc toujours **dans le pipeline**, appris sur le train seulement.

**Fichier dérivé** : `daily_sales.csv` (dataset UCI Online Retail, fourni par le formateur). Il ne sert que pour la régression du J1 et la descente de gradient du bonus C3.2.

**Limites des données** :
- anglais uniquement ;
- avis tronqués vers 1 000 caractères ;
- catégories de produits inconnues ;
- avis assez anciens ;
- étiquettes déduites de la note, alors que le texte la contredit parfois (on a trouvé des avis enthousiastes étiquetés négatifs au J2).

## 3. Démarche

- **Référence naïve** : `DummyClassifier` (classe majoritaire), qui fait 0,500.
- **Modèles comparés (J2)** : Naive Bayes multinomial, régression logistique et SVM linéaire, tous dans le même pipeline TF-IDF (unigrammes + bigrammes, `min_df=2`, `sublinear_tf`). En bonus, on a aussi testé ComplementNB, une logistique sur n-grammes de caractères, et au J3 un réseau de neurones (MLP Keras).
- **Protocole** :
  - au J2, tous les choix sont faits sur la validation, et le test reste fermé ;
  - au J3, on fait une validation croisée stratifiée en 5 plis sur le jeu de développement (train + validation, 24 000 avis) ;
  - toujours au J3, on optimise avec un `RandomizedSearchCV` (8 combinaisons, CV à 3 plis) sur C, `ngram_range` et `min_df` ;
  - le seuil est choisi sur des probabilités hors-échantillon (`cross_val_predict`) ;
  - enfin, **le test est ouvert une seule fois**.
- **Métriques** : l'accuracy en métrique principale, et le F1, la precision, le recall et la ROC AUC en complément. Pour mesurer l'incertitude, on utilise l'écart-type de la validation croisée et un bootstrap sur le test (1 000 tirages).

## 4. Résultats

**Validation croisée sur 5 plis (J3)**

| Modèle | Accuracy | F1 | Accuracy train |
|---|---|---|---|
| SVM linéaire | 0,903 ± 0,003 | 0,902 | 0,996 |
| Régression logistique (C = 4) | 0,900 ± 0,003 | 0,900 | 0,989 |
| Naive Bayes | 0,880 ± 0,006 | 0,878 | 0,970 |
| Dummy (J2, validation) | 0,500 | 0 | — |

L'écart SVM / logistique (0,003) vaut environ un écart-type, donc ce n'est **pas une vraie différence**. Naive Bayes, lui, est nettement en dessous.

**Test (une seule fois, logistique optimisée, seuil 0,5)**

| | prédit négatif | prédit positif |
|---|---|---|
| **vrai négatif** | 2 725 (VN) | 275 (FP) |
| **vrai positif** | 308 (FN) | 2 692 (VP) |

Sur le test, on obtient :
- **accuracy 0,903** (IC 95 % bootstrap : [0,895 ; 0,910]) ;
- precision 0,907 ;
- recall 0,897 ;
- F1 0,902 ;
- **AUC 0,965**.

Les métriques sont recalculées à la main et vérifiées avec scikit-learn. Le résultat est cohérent avec la validation croisée (environ 0,90), donc pas de surprise sur le test.

**ML ou DL (même protocole : fit sur le train, évaluation sur la validation)**

| Modèle | Accuracy | AUC | Temps d'entraînement |
|---|---|---|---|
| Logistique optimisée | 0,898 | 0,963 | environ 4 s |
| MLP 5000-64-1 (dropout 0,5, EarlyStopping) | 0,887 | 0,957 | environ 6 s |
| Naive Bayes | 0,879 | 0,950 | environ 2 s |

Le MLP (320 129 paramètres) s'arrête à l'epoch 7 et garde l'epoch 4. Il fait moins bien que la logistique.

Deux expériences de diagnostic :
- un réseau surdimensionné, sans régularisation, surapprend dès l'epoch 1 : la val_loss passe de 0,295 à 0,770 ;
- avec un batch de 1024, le réseau n'a pas convergé en 4 epochs.

**Courbe d'apprentissage** : la validation passe de 0,848 (1 600 avis) à 0,898 (16 000 avis) et monte encore un peu. Plus de données aideraient, mais le gain diminue.

## 5. Modèle retenu

On a retenu la **régression logistique optimisée** : TF-IDF unigrammes + bigrammes, `min_df=3`, `C=8`, avec un **seuil à 0,5**. Plusieurs raisons :

- **Performance** : elle est à égalité avec le SVM (l'écart est dans le bruit) et meilleure que Naive Bayes et que le MLP.
- **Besoin métier** : elle donne une **probabilité**. On peut donc trier les avis du plus négatif au moins négatif et repérer les avis ambigus, ce que le LinearSVC ne fait pas.
- **Interprétabilité** : les coefficients se lisent directement. Les mots les plus positifs sont *great, excellent, perfect, love* ; les plus négatifs sont *not, boring, poor, disappointed, waste*.
- **Coût** : quelques secondes d'entraînement, et une prédiction instantanée.

**Le seuil** : celui qui maximise le F1 est 0,44, mais il ne gagne que 0,002 de F1, donc on garde 0,5 (classes équilibrées, coûts proches). Par contre, les **avis ambigus** (probabilité entre 0,4 et 0,6) sont **signalés**. Ils représentent 7,4 % des avis, et l'accuracy n'y est que de 0,562, contre 0,928 pour les autres.

**Ce que le modèle ne comprend pas** (testé en 3.3.d) :
- « not bad at all » → 0,04 : la double négation est ratée ;
- « Great, it broke on the first day. » → 0,49 : le sarcasme le fait hésiter ;
- « It does the job. » → 1,00 : un avis neutre est forcé en positif.

## 6. Industrialisation

**Architecture** :

```
utilisateur → WebApp Streamlit (port 8501) → API FastAPI (port 8000) → model.joblib
```

L'interface n'importe pas le modèle, elle appelle l'API : le front et le back sont séparés.

- **Entraînement reproductible** : le script `app/train_model.py` refait le découpage du J3, entraîne sur les 24 000 avis de dev, évalue une fois sur le test, puis sauvegarde le **pipeline complet** (nettoyage + TF-IDF + modèle) dans `model.joblib`, avec une fiche `model.json`. La fiche contient la version, la date, les versions de Python et de scikit-learn, l'empreinte SHA-256 des données, le seuil, les métriques et les limites.
  - On retrouve exactement les métriques du J3 : accuracy 0,9028, AUC 0,9653.
  - La fonction `nettoyer` est dans le module `api/features.py`, pour que le pipeline se recharge dans un autre processus.
- **API** :
  - `POST /predict` renvoie le sentiment, la probabilité, la version du modèle et des avertissements (« texte de moins de 4 mots », « avis ambigu »).
  - Le contrat Pydantic impose un texte de 3 à 5 000 caractères, qui ne soit pas que des espaces, sans champ en trop. Sinon, l'API répond 422.
  - Les autres codes d'erreur : 503 si le modèle est absent, et un 500 générique (la trace reste dans les logs du serveur).
  - En bonus : `GET /model-info`, `POST /predict_batch`, et un journal CSV de chaque prédiction.
- **Recette** (dans `/docs`) :
  - l'exemple donne 200 et « positive » ;
  - « ok » donne 422 (trop court) ;
  - un corps vide donne 422 (missing) ;
  - un champ `label` en plus donne 422 (extra_forbidden).
- **Interface** :
  - une zone de texte et un bouton « Prédire » ;
  - le résultat s'affiche avec `st.metric` (sentiment et probabilité), avec les avertissements ;
  - un message clair s'affiche si l'API est injoignable ;
  - les erreurs 422 sont détaillées ;
  - les limites sont affichées en permanence.
- **Tests** : `pytest -q` donne **13 passed**. On teste :
  - une prédiction valide ;
  - 3 cas hors bornes ;
  - un champ manquant ;
  - un champ en trop ;
  - la cohérence (avis positif → positive, avis négatif → negative) ;
  - l'avertissement sur un texte d'un seul mot ;
  - `/model-info` et `/predict_batch` ;
  - l'interface quand l'API est arrêtée, avec `AppTest`.
- **Reproductibilité** :
  - graine 42 partout ;
  - versions figées dans `requirements.txt` ;
  - un conteneur Docker (`docker compose up --build`), avec lequel on a testé que l'API et la WebApp répondent ;
  - un workflow GitHub Actions qui lance `pytest` à chaque push.

**Écart avec le document de TP** : on a travaillé en Python 3.12 avec scikit-learn 1.10 (et non 3.11 / 1.9), car c'est la version installée sur nos postes. Les résultats sont quand même identiques à la correction. Comme le modèle doit être rechargé avec la même version de scikit-learn, on a aligné `requirements.txt` et le Dockerfile sur nos versions.

## 7. Limites et MLOps

**Limites et biais** :
- **Langue et classes** : anglais seulement, et pas de classe neutre.
- **Compréhension** : le modèle est un sac de mots, il ne comprend ni les négations ni le sarcasme.
- **Étiquettes** : certaines sont fausses, donc 100 % d'accuracy est impossible.
- **Biais par thème** : au J2, le segment Musique a 62 % d'avis positifs et le segment Produits 39 %. Le modèle peut avoir appris des mots de thème qui n'ont rien à voir avec le sentiment.
- **Ce qu'il ne fait pas** : il ne détecte pas les faux avis et ne dit pas *pourquoi* le client est mécontent.

**Déploiement** : on a trois options.
1. Un serveur (VM) avec uvicorn derrière un reverse proxy.
2. Le **conteneur Docker**, déjà prêt et testé en local.
3. Un service cloud qui fait tourner des conteneurs (Cloud Run, Azure Container Apps…).

Pour un service interne au service client, on choisirait le conteneur, qui est simple à déplacer et à mettre à jour.

**À surveiller en production** :
- **Technique** : le taux d'erreurs (422 / 500), le temps de réponse et la disponibilité (`/health`).
- **Données** : la longueur des avis, la part de mots inconnus du vocabulaire, et la langue.
  - Exemple réel : on a calculé un **PSI sur le nombre de mots** entre l'entraînement et les requêtes reçues par l'API (bonus C4.2). Avec 300 vrais avis, le PSI vaut 0,049, donc c'est stable. Avec 300 requêtes ne contenant que des titres (une dérive simulée), le PSI vaut 8,5 : la dérive est bien détectée.
- **Prédictions** : la part d'avis prédits négatifs, la part d'avis ambigus, et la distribution des probabilités.
- **Performance réelle** : sur un échantillon d'avis relus par le service client chaque mois, l'accuracy et le recall des négatifs.

**À versionner** :
- le code (Git) ;
- le modèle et sa fiche (`model.json`, version `1.0.0`) ;
- l'empreinte SHA-256 des données d'entraînement ;
- les essais d'entraînement : on les a enregistrés dans **MLflow** (bonus A4.3), avec 8 essais sur C et `min_df`, dont le meilleur est C = 8, `min_df` = 3, à 0,897 en CV.

**Quand réentraîner** :
- si le PSI dépasse 0,25 ;
- si l'accuracy mesurée sur les avis relus baisse de plus de 2 points (par exemple sous 0,88) ;
- ou de toute façon régulièrement, par exemple tous les 6 mois, avec des avis récents étiquetés.

Avant de mettre en production un nouveau modèle, on le compare à l'ancien sur le même jeu de test.

**Exemples de dérive pour notre projet** :
- **Data drift** : les entrées changent. Par exemple, la plateforme commence à vendre une nouvelle catégorie de produits, ou les clients écrivent des avis beaucoup plus courts depuis le mobile, avec des emojis et de l'argot. La distribution du nombre de mots et du vocabulaire change.
- **Model drift** : le lien entre le texte et le sentiment change. Par exemple, un mot qui devient ironique ou à la mode (« sick » ou « insane » pour dire génial), ou un produit précis (« battery ») qui devient associé à un défaut connu. Les entrées ont l'air normales, mais le modèle se trompe de plus en plus.

## Questions de recul (Jour 4)

**1. Pourquoi sérialiser le pipeline complet plutôt que le modèle seul ?**

Pour que l'API reçoive le texte brut et fasse exactement la même préparation qu'à l'entraînement : nettoyage, TF-IDF avec le même vocabulaire et les mêmes IDF. Si on ne sauvegardait que la logistique, il faudrait recoder la préparation dans l'API, avec un gros risque d'écart (training-serving skew) et des prédictions fausses sans aucune erreur visible.

**2. Différence entre 400 et 422 ?**

- **422** : la requête ne respecte pas le contrat (type, bornes, champ manquant ou en trop). C'est Pydantic qui le renvoie automatiquement, avant toute prédiction.
- **400** : la requête est bien formée, mais refusée par une **règle métier**. Par exemple, si on décidait de refuser les avis qui ne sont pas en anglais.

**3. Pourquoi l'interface n'utilise-t-elle pas `joblib.load` ?**

Pour séparer le front et le back. Le modèle n'est chargé qu'à un seul endroit, l'API. L'interface n'a donc pas besoin de scikit-learn ni du fichier du modèle, et on peut mettre à jour le modèle sans toucher à l'interface. D'autres clients (une autre appli, un script) peuvent utiliser la même API, et les contrôles (validation, avertissements, journal) sont toujours appliqués.

**4. Un exemple de data drift et de model drift pour notre projet ?**

- *Data drift* : des avis beaucoup plus courts, avec des emojis, venant d'une nouvelle appli mobile. Ça se voit avec le PSI sur le nombre de mots.
- *Model drift* : un mot dont le sens change (« sick » = génial) ou un produit associé à un nouveau défaut. Le texte a l'air normal, mais le lien entre les mots et le sentiment a changé, et ça ne se voit qu'avec des étiquettes (avis relus).

**5. Quels indicateurs surveiller en production ?**

- le taux d'erreurs et le temps de réponse de l'API ;
- le PSI sur le nombre de mots et la part de mots inconnus ;
- la part d'avis prédits négatifs et la part d'avis ambigus ;
- et, sur un échantillon relu chaque mois, l'accuracy et le recall des avis négatifs.
