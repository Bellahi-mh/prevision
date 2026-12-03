"""Étape 3 - Application de prédiction du risque de retard.
Lancement : streamlit run app.py
"""
import datetime
import os
import runpy

import joblib
import streamlit as st

from transformation import COMPAGNIES, construire_entree

st.set_page_config(page_title="Risque de retard", page_icon="✈️")
st.title("✈️ Prévision du risque de retard d'un vol")
st.caption("Modèle : KNN (K = 11) · Retard = arrivée avec 15 minutes ou plus de retard")


# 1. Charger le modèle sauvegardé (une seule fois)
@st.cache_resource
def charger():
    # En ligne (Streamlit Cloud), le modèle n'existe pas encore : on le crée une seule fois.
    if not os.path.exists("modele_final.joblib"):
        runpy.run_path("modele.py")
    return joblib.load("modele_final.joblib")


sauvegarde = charger()
modele, seuil, tables = sauvegarde["modele"], sauvegarde["seuil"], sauvegarde["tables"]
aeroports = tables["aeroports"]

# 2. Formulaire : ce que le voyageur connaît avant le départ
col1, col2 = st.columns(2)
with col1:
    date = st.date_input("Date du vol", datetime.date(2024, 7, 15))
    compagnie = st.selectbox("Compagnie", list(COMPAGNIES), format_func=lambda c: COMPAGNIES[c])
    origine = st.selectbox("Aéroport de départ", aeroports, index=aeroports.index("ATL"))
with col2:
    depart = st.time_input("Heure de départ prévue", datetime.time(18, 0))
    arrivee = st.time_input("Heure d'arrivée prévue", datetime.time(20, 0))
    destination = st.selectbox("Aéroport d'arrivée", aeroports, index=aeroports.index("LGA"))

# Trajet absent des données -> on demande la distance et la durée
distance = duree = None
if f"{origine}-{destination}" not in tables["trajets"]:
    st.info("Trajet absent des données : indiquez la distance et la durée.")
    distance = st.number_input("Distance (miles)", 50, 5000, 700)
    duree = st.number_input("Durée prévue (minutes)", 20, 700, 130)

# 3. Prédiction
if st.button("Prédire", type="primary"):
    if origine == destination:
        st.error("Le départ et l'arrivée doivent être différents.")
    else:
        X = construire_entree(tables, date, depart.hour * 100 + depart.minute,
                              arrivee.hour * 100 + arrivee.minute,
                              compagnie, origine, destination, distance, duree)
        p = modele.predict_proba(X)[0, 1]
        voisins = round(p * 11)

        if p >= seuil:
            st.error(f"⚠️ RETARD PROBABLE — {voisins} vols similaires sur 11 étaient en retard")
        else:
            st.success(f"✅ À L'HEURE — seulement {voisins} vol(s) similaire(s) sur 11 en retard")
        st.progress(float(p))
        st.caption(f"Seuil de décision : 3 voisins sur 11 ({seuil:.0%})")

        with st.expander("Voir les données envoyées au modèle"):
            st.dataframe(X.T.rename(columns={0: "valeur"}).astype(str))
