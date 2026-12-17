# Preuves du jour 4

| Fichier | Contenu |
|---|---|
| `pytest.txt` | sortie de `pytest -q` (et le détail en `-v`) : 13 tests verts |
| `recette_api.txt` | réponses réelles de l'API pour les 4 cas de la recette 4.3.b + l'exemple curl du README |
| `psi_avis_normaux.txt` | bonus C4.2 : PSI sur le nombre de mots, 300 vrais avis envoyés à l'API -> 0,049 (stable) |
| `psi_titres_seuls.txt` | bonus C4.2 : PSI quand on n'envoie que des titres (dérive simulée) -> 8,48 (dérive) |
| `docker.txt` | bonus A4.1 : `docker compose up --build`, l'API et la WebApp répondent dans les conteneurs |
| `mlflow.txt` | bonus A4.3 : les 8 essais enregistrés dans MLflow |

## Captures d'écran de la recette (4.3.b)

Dans http://127.0.0.1:8000/docs, `POST /predict` > *Try it out* :

| Capture | Cas testé | Résultat obtenu |
|---|---|---|
| `01_requete_valide.png` | l'exemple du schéma | 200, `positive`, probabilité 0,9991 |
| `02_hors_bornes.png` | `{"text": "ok"}` | 422, `string_too_short` (minimum 3 caractères) |
| `03_champ_manquant.png` | `{}` | 422, `missing` sur `text` |
| `04_champ_en_trop.png` | `{"text": "Great product", "label": 1}` | 422, `extra_forbidden` sur `label` |
| `05_webapp.png` | interface Streamlit, un avis prédit | sentiment + probabilité affichés, limites en bleu |
| `06_webapp_api_arretee.png` | interface avec l'API arrêtée | message « API injoignable » sans plantage |
