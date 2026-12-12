"""Étape 2 - Modèle : on ré-entraîne les modèles des étudiants 4-5 sur train.xlsx, on vérifie sur test.xlsx,
puis on enregistre le modèle déployé.
Lancement : python modele.py  ->  crée modele_final.joblib
"""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

CIBLE = "delay_risk"
DEPLOYE = "Random Forest + paramétrage ★"

# Matrices de confusion du notebook des étudiants 4-5 (Untitled10.ipynb, cellule 10)
ATTENDU = {"Decision Tree": [[1251, 314], [296, 115]], "Random Forest": [[1535, 30], [391, 20]],
           "Naive Bayes": [[271, 1294], [63, 348]], "KNN": [[1440, 125], [362, 49]]}


def charger_split():
    """Même lecture que les étudiants 4-5 (cellules 2 et 4)."""
    train, test = pd.read_excel("train.xlsx"), pd.read_excel("test.xlsx")
    return train.drop(CIBLE, axis=1), train[CIBLE], test.drop(CIBLE, axis=1), test[CIBLE]


def modeles():
    """Les 4 modèles des étudiants 4-5 (cellule 6, à l'identique) + le modèle déployé."""
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(),
        # Le Random Forest des étudiants 4-5 + 2 paramètres :
        DEPLOYE: RandomForestClassifier(random_state=42,
                                        class_weight="balanced",  # compense le déséquilibre 79 % / 21 %
                                        min_samples_leaf=5),      # au moins 5 vols par feuille
    }


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = charger_split()
    for nom, m in modeles().items():
        m.fit(X_train, y_train)
        cm = confusion_matrix(y_test, m.predict(X_test)).tolist()
        verif = "" if nom not in ATTENDU else ("  ✔ identique au notebook" if cm == ATTENDU[nom] else "  ✘ DIFFÉRENT")
        print(f"{nom:32s} {cm}{verif}")
    joblib.dump(m, "modele_final.joblib", compress=3)       # m = le dernier = modèle déployé
    print("modele_final.joblib enregistré")
