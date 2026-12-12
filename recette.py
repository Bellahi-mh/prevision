"""recette.py — Transformation d'un vol en 132 colonnes (même préparation que train.xlsx / test.xlsx).

Les paramètres (moyennes, écarts-types, fréquences des aéroports, États) sont dans recette.json.
"""
import json
import os

import pandas as pd

# Paramètres de la préparation
R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "recette.json"), encoding="utf-8"))
COLS = R["cols"]          # les 132 colonnes, dans le même ordre que train.xlsx


def periode(heure):
    """Étape 4 : période de la journée selon l'heure de départ."""
    if heure <= 5:
        return "night"        # 0h - 5h
    if heure <= 11:
        return "morning"      # 6h - 11h
    if heure <= 17:
        return "afternoon"    # 12h - 17h
    return "evening"          # 18h - 23h


def encoder(vols):
    """Entrée : un tableau de vols avec 10 colonnes brutes :
       month, day_of_month, day_of_week, crs_dep_time, crs_arr_time, crs_elapsed_time,
       distance, op_unique_carrier, origin, dest
    Sortie : le même nombre de lignes avec les 132 colonnes du modèle."""
    out = pd.DataFrame(0.0, index=vols.index, columns=COLS)
    brut = pd.DataFrame(index=vols.index)

    # Valeurs déjà numériques
    for c in ["month", "day_of_month", "day_of_week", "crs_elapsed_time", "distance"]:
        brut[c] = vols[c].astype(float)

    # Étape 3 : heures HHMM -> minutes depuis minuit (ex. 1830 -> 18*60 + 30 = 1110)
    brut["crs_dep_minutes"] = (vols["crs_dep_time"] // 100) * 60 + vols["crs_dep_time"] % 100
    brut["crs_arr_minutes"] = (vols["crs_arr_time"] // 100) * 60 + vols["crs_arr_time"] % 100

    # Étape 4 : période de la journée (1 pour la bonne période, 0 pour les autres)
    p = (vols["crs_dep_time"] // 100).map(periode)
    for nom in ["night", "morning", "afternoon", "evening"]:
        brut["period_" + nom] = (p == nom).astype(float)

    # Étape 6 : StandardScaler -> (valeur - moyenne) / écart-type, avec les paramètres de train.xlsx
    for c, (moyenne, ecart_type) in R["scal"].items():
        out[c] = (brut[c] - moyenne) / ecart_type

    # Étape 5 : trafic des aéroports (nombre de vols dans train.xlsx, déjà standardisé)
    #           aéroport jamais vu dans train.xlsx -> 0 vol -> valeur freq0
    out["origin_freq"] = vols["origin"].map(R["freq"]["origin"]).fillna(R["freq0"]["origin"])
    out["dest_freq"] = vols["dest"].map(R["freq"]["dest"]).fillna(R["freq0"]["dest"])

    # Étape 7 : One-Hot -> 1 dans la colonne de la compagnie, de l'État de départ et de l'État d'arrivée
    for i, vol in vols.iterrows():
        for col in ["op_unique_carrier_" + vol["op_unique_carrier"],
                    "origin_state_nm_" + R["state"].get(vol["origin"], ""),
                    "dest_state_nm_" + R["state"].get(vol["dest"], "")]:
            if col in out.columns:
                out.at[i, col] = 1.0

    return out
