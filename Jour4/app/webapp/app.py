"""
Interface Streamlit — Jour 4, activité 4.4.

L'interface NE charge PAS le modèle : elle APPELLE l'API (séparation front / back).
Lancement (depuis app/, l'API étant démarrée dans un autre terminal) :
    streamlit run webapp/app.py
Variable d'environnement : API_URL (défaut http://127.0.0.1:8000)
"""
from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 10

st.set_page_config(page_title="Sentiment des avis", page_icon="💬")
st.title("Polarité d'un avis client")


def appeler_api(methode: str, chemin: str, donnees: dict | None = None):
    """Appel HTTP avec messages d'erreur compréhensibles."""
    # 4.4.c - API injoignable, 422, autres erreurs
    try:
        r = requests.request(methode, f"{API_URL}{chemin}", json=donnees, timeout=TIMEOUT)
    except requests.exceptions.RequestException:
        st.error(f"API injoignable à l'adresse {API_URL}. "
                 "Lancez-la dans un autre terminal (depuis app/) : `uvicorn api.main:app --reload`")
        return None

    if r.status_code == 422:
        erreurs = r.json().get("detail", [])
        st.error("Requête refusée par l'API (422) :")
        for e in erreurs:
            champ = " > ".join(str(x) for x in e.get("loc", []) if x != "body")
            st.write(f"- **{champ or 'requête'}** : {e.get('msg')}")
        return None
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        st.error(f"Erreur {r.status_code} : {detail}")
        return None
    return r.json()


with st.sidebar:
    st.caption(f"API : {API_URL}")
    etat = appeler_api("GET", "/health")
    if etat:
        st.success(f"API joignable — modèle chargé : {etat['model_loaded']} (version {etat['model_version']})")

# 4.4.d - limites toujours visibles
st.info("Ce modèle classe la **polarité** (positif / négatif) d'un avis : il **ne détecte pas les faux avis**. "
        "Avis en **anglais uniquement**, pas de classe neutre.")

# 4.4.a - saisie
texte = st.text_area("Avis client (en anglais)",
                     value="Great product, works exactly as described. Fast delivery.", height=150)
donnees = {"text": texte}

# 4.4.b - prédiction
if st.button("Prédire", type="primary"):
    resultat = appeler_api("POST", "/predict", donnees)
    if resultat:
        positif = resultat["sentiment"] == "positive"
        col1, col2 = st.columns(2)
        col1.metric("Sentiment", "😀 Positif" if positif else "😞 Négatif")
        col2.metric("Probabilité d'être positif", f"{resultat['positive_probability']:.0%}")
        for w in resultat["warnings"]:
            st.warning(w)
        st.caption(f"Version du modèle : {resultat['model_version']}")
