"""Étape 2 - Reconstruction du modèle final des étudiants 4 et 5, vérification et sauvegarde.
Modèle retenu (livrable 2) : KNN, K = 11, Random Over Sampling, seuil = 0,272727.
"""
import joblib
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from transformation import CATEGORIELLES, NUMERIQUES, VARIABLES, charger_donnees, creer_tables

SEUIL = 0.272727          # = 3/11 : retard si au moins 3 voisins sur 11 étaient en retard

# 1. Mêmes données et même découpage que les étudiants 4 et 5
df = charger_donnees()
X, y = df[VARIABLES], df["retard"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 2. Le pipeline : prétraitement -> rééquilibrage -> KNN
modele = Pipeline([
    ("pretraitement", ColumnTransformer([
        ("num", StandardScaler(), NUMERIQUES),                          # standardisation
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORIELLES),  # one-hot
    ])),
    ("reequilibrage", RandomOverSampler(random_state=42)),  # seulement pendant l'apprentissage
    ("knn", KNeighborsClassifier(n_neighbors=11)),
])
modele.fit(X_train, y_train)

# 3. Vérification : on doit retrouver exactement la matrice de confusion du livrable 2
proba = modele.predict_proba(X_test)[:, 1]
matrice = confusion_matrix(y_test, (proba >= SEUIL).astype(int)).tolist()
print("Matrice obtenue  :", matrice)
print("Matrice attendue : [[405, 1139], [57, 367]]")
print("MODÈLE IDENTIQUE" if matrice == [[405, 1139], [57, 367]] else "DIFFÉRENCE !")

# 4. Sauvegarde : le modèle, son seuil et les tables des trajets
joblib.dump({"modele": modele, "seuil": SEUIL, "tables": creer_tables(df)}, "modele_final.joblib")
print("Fichier créé : modele_final.joblib")
