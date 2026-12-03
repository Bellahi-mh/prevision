"""Étape 1 - Transformation : un vol saisi par l'utilisateur -> les 10 variables du modèle.
Mêmes variables et même nettoyage que les étudiants 4 et 5 (livrable 2).
"""
import pandas as pd

FICHIER_BRUT = "Fligth dataset.xlsx"

# Variables utilisées par les étudiants 4 et 5
NUMERIQUES = ["month", "day_of_month", "day_of_week", "crs_dep_time", "crs_arr_time",
              "crs_elapsed_time", "distance"]
CATEGORIELLES = ["op_unique_carrier", "origin", "dest"]
VARIABLES = NUMERIQUES + CATEGORIELLES

COMPAGNIES = {"AS": "Alaska Airlines", "G4": "Allegiant Air", "AA": "American Airlines",
              "DL": "Delta Air Lines", "9E": "Endeavor Air", "MQ": "Envoy Air",
              "F9": "Frontier Airlines", "HA": "Hawaiian Airlines", "B6": "JetBlue Airways",
              "OH": "PSA Airlines", "YX": "Republic Airline", "OO": "SkyWest Airlines",
              "WN": "Southwest Airlines", "NK": "Spirit Airlines", "UA": "United Airlines"}


def charger_donnees(fichier=FICHIER_BRUT):
    """Nettoyage des étudiants 4 et 5 : on retire les vols annulés et déroutés (-> 9 836 vols),
    puis on crée la cible retard (1 si arr_delay >= 15 min)."""
    df = pd.read_excel(fichier)
    df = df[(df["cancelled"] == 0) & (df["diverted"] == 0)].copy()
    df["retard"] = (df["arr_delay"] >= 15).astype(int)
    return df


def creer_tables(df):
    """Ce que l'utilisateur ne connaît pas : la distance et la durée prévue de chaque trajet."""
    trajets = df.groupby(["origin", "dest"])[["distance", "crs_elapsed_time"]].median()
    return {
        "trajets": {f"{o}-{d}": (float(r.distance), float(r.crs_elapsed_time))
                    for (o, d), r in trajets.iterrows()},
        "aeroports": sorted(set(df["origin"]) | set(df["dest"])),
    }


def construire_entree(tables, date, heure_depart, heure_arrivee, compagnie, origine, destination,
                      distance=None, duree=None):
    """Retourne un tableau d'une ligne avec les 10 variables du modèle.
    date : datetime.date | heures : format HHMM (ex. 1430) | compagnie : code (ex. 'AA')."""
    if distance is None or duree is None:
        connu = tables["trajets"].get(f"{origine}-{destination}")
        if connu is None:
            raise ValueError(f"Trajet {origine} -> {destination} inconnu : "
                             "indiquez la distance et la durée.")
        distance, duree = connu

    vol = {
        "month": date.month,
        "day_of_month": date.day,
        "day_of_week": date.isoweekday(),        # 1 = lundi ... 7 = dimanche
        "crs_dep_time": heure_depart,
        "crs_arr_time": heure_arrivee,
        "crs_elapsed_time": float(duree),
        "distance": float(distance),
        "op_unique_carrier": compagnie,
        "origin": origine,
        "dest": destination,
    }
    return pd.DataFrame([vol])[VARIABLES]
