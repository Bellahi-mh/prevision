"""AeroPrévision — application de prédiction du risque de retard des vols (Étudiant 6 : Déploiement).
Lancement : streamlit run app.py
"""
import datetime
import os
import runpy

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from modele import ATTENDU, DEPLOYE, charger_split, modeles
from recette import COLS, R, encoder

st.set_page_config(page_title="AeroPrévision", page_icon="✈️", layout="wide")

OR, BLEU, ROUGE, VERT, GRIS = "#d4af37", "#5dade2", "#e74c3c", "#2ecc71", "#8fa3c4"
JOURS = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
MOIS = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin", "Juillet", "Août", "Septembre", "Octobre",
        "Novembre", "Décembre"]
COMPAGNIES = {"AS": "Alaska Airlines", "G4": "Allegiant Air", "AA": "American Airlines",
              "DL": "Delta Air Lines", "9E": "Endeavor Air", "MQ": "Envoy Air",
              "F9": "Frontier Airlines", "HA": "Hawaiian Airlines", "B6": "JetBlue Airways",
              "OH": "PSA Airlines", "YX": "Republic Airline", "OO": "SkyWest Airlines",
              "WN": "Southwest Airlines", "NK": "Spirit Airlines", "UA": "United Airlines"}
PERIODES = {"night": "Nuit (0h–5h)", "morning": "Matin (6h–11h)",
            "afternoon": "Après-midi (12h–17h)", "evening": "Soir (18h–23h)"}
px.defaults.template = "plotly_white"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, h1, h2, h3, h4 {font-family: 'Poppins', sans-serif;}
.block-container {padding-top: 1.2rem; max-width: 1280px;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #0d1b33 0%, #071022 100%); border-right: 1px solid #22314f;}
.hero {background: linear-gradient(120deg, #0f2347 0%, #1b3a6b 55%, #2a4f8a 100%);
       border: 1px solid #2c4470; border-radius: 18px; padding: 26px 32px; margin-bottom: 22px; position: relative; overflow: hidden;}
.hero:after {content: "✈"; position: absolute; right: 30px; top: -10px; font-size: 130px; color: rgba(212,175,55,.13); transform: rotate(-20deg);}
.hero h1 {color: #fff; font-weight: 700; font-size: 2rem; margin: 0;}
.hero p {color: #b9c6dc; margin: 6px 0 0 0; font-size: 1rem;}
.gold {color: #d4af37;}
[data-testid="stSidebar"], [data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span {color: #e8edf5 !important;}
[data-testid="stSidebar"] .gold {color: #d4af37 !important;}
[data-testid="stSidebar"] button svg {fill: #e8edf5;}
[data-testid="stForm"] label, [data-testid="stForm"] label p {color: #e8edf5 !important;}
div[data-testid="stMetric"] label, div[data-testid="stMetric"] p {color: #b9c6dc !important;}
.etape {color: #e8edf5;}
div[data-testid="stMetric"] {background: #131f38; border: 1px solid #24365c; border-radius: 14px; padding: 14px 18px;}
div[data-testid="stMetricValue"] {color: #d4af37;}
[data-testid="stForm"] {background: #101b33; border: 1px solid #24365c; border-radius: 16px; padding: 18px 22px;}
.stButton > button, .stFormSubmitButton > button {background: linear-gradient(90deg, #d4af37, #f1d277) !important;
       color: #0a1324 !important; font-weight: 700 !important; border: none !important; border-radius: 10px !important;}
.pass {background: linear-gradient(135deg, #f8f5ec 0%, #ece4cc 100%); color: #13213d; border-radius: 18px;
       padding: 20px 26px; box-shadow: 0 10px 30px rgba(0,0,0,.35);}
.pass .top {display:flex; justify-content:space-between; font-size:.8rem; letter-spacing:2px; color:#6b5a2b; font-weight:600;}
.pass .route {display:flex; align-items:center; justify-content:space-between; margin:10px 0 2px 0;}
.pass .code {font-size:2.6rem; font-weight:700; letter-spacing:2px;}
.pass .ville {display:flex; justify-content:space-between; font-size:.75rem; color:#6b6b6b; margin-bottom:8px;}
.pass .plane {font-size:1.6rem; color:#b8952b;}
.pass .info {display:flex; justify-content:space-between; font-size:.85rem; color:#4a4a4a; border-top:2px dashed #c9b77f; padding-top:10px;}
.pass .info b {display:block; color:#13213d; font-size:1rem;}
.stamp {margin-top:14px; border-radius:12px; padding:10px 16px; font-weight:700; font-size:1.15rem; text-align:center;}
.stamp small {display:block; font-weight:600; font-size:.8rem; opacity:.95;}
.stamp.retard {background:#e74c3c; color:#fff;}
.stamp.heure {background:#1e8449; color:#fff;}
.section {font-weight:600; font-size:1.15rem; color:#b8901f; margin: 6px 0 4px 0;}
.facteur {background:#131f38; border:1px solid #24365c; border-radius:12px; padding:10px 14px; margin-bottom:8px;
          display:flex; justify-content:space-between; align-items:center;}
.facteur .nom {color:#b9c6dc; font-size:.85rem;} .facteur .val {font-weight:600; color:#fff;}
.badge {border-radius:20px; padding:3px 12px; font-weight:700; font-size:.85rem;}
.badge.haut {background:#4a1c1c; color:#ff8a7a;} .badge.bas {background:#123d2a; color:#7be0a5;}
.etape {background:#131f38; border:1px solid #24365c; border-left:5px solid #d4af37; border-radius:12px;
        padding:12px 16px; margin-bottom:10px;}
.etape b {color:#d4af37;}
.ok {background:#123d2a; color:#7be0a5; border-radius:10px; padding:10px 14px; font-weight:600; margin:6px 0;}
</style>
""", unsafe_allow_html=True)


def hero(titre, sous_titre):
    st.markdown(f'<div class="hero"><h1>{titre}</h1><p>{sous_titre}</p></div>', unsafe_allow_html=True)


def section(texte):
    st.markdown(f'<div class="section">{texte}</div>', unsafe_allow_html=True)


def sombre(fig, hauteur=340):
    fig.update_layout(height=hauteur, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=50, b=10), font=dict(family="Poppins", color="#13213d"),
                      separators=", ")                       # virgule décimale (format français)
    return fig


def pct(x, d=1):
    return f"{x * 100:.{d}f} %".replace(".", ",")


def periode(heure):
    return "night" if heure <= 5 else "morning" if heure <= 11 else "afternoon" if heure <= 17 else "evening"


def matrice(cm, titre, hauteur=330):
    (tn, fp), (fn, tp) = cm
    z = [[tn, fp], [fn, tp]]
    noms = [["Bien prédits", "Fausses alertes"], ["Retards manqués", "Retards détectés"]]
    fig = go.Figure(go.Heatmap(
        z=[[1, 0], [0, 1]], colorscale=[[0, "#7b2a2a"], [1, "#1e6b45"]], showscale=False,
        x=["Prédit : à l'heure", "Prédit : retard"], y=["Réel : à l'heure", "Réel : retard"],
        text=[[f"<b>{z[i][j]}</b><br>{noms[i][j]}" for j in range(2)] for i in range(2)],
        texttemplate="%{text}", textfont={"size": 16, "color": "#ffffff"}, xgap=4, ygap=4, hoverinfo="skip"))
    return sombre(fig, hauteur).update_layout(title=titre, yaxis_autorange="reversed")


# ------------------------------------------------------------------ Chargement (une seule fois)
@st.cache_resource
def charger_modele():
    if not os.path.exists("modele_final.joblib"):          # en ligne : le modèle est créé une fois
        runpy.run_path("modele.py", run_name="__main__")
    return joblib.load("modele_final.joblib")


@st.cache_data
def charger_brut():
    """Fichier brut : 10 000 vols. On retire les 122 vols annulés -> 9 878 vols (= train + test)."""
    brut = pd.read_excel("Fligth dataset.xlsx")
    df = brut[brut["cancelled"] == 0].copy()
    df["retard"] = (df["dep_delay"] >= 15).astype(int)     # = delay_risk
    df["heure"] = df["crs_dep_time"] // 100
    df["periode"] = df["heure"].map(periode)
    return brut, df


@st.cache_data
def evaluer():
    """Entraîne les 5 modèles sur train.xlsx et les évalue sur test.xlsx."""
    X_train, y_train, X_test, y_test = charger_split()
    lignes, cms = [], {}
    for nom, m in modeles().items():
        m.fit(X_train, y_train)
        p = m.predict(X_test)
        cms[nom] = confusion_matrix(y_test, p).tolist()
        lignes.append({"Modèle": nom, "Accuracy": accuracy_score(y_test, p),
                       "Precision": precision_score(y_test, p, zero_division=0),
                       "Recall": recall_score(y_test, p, zero_division=0),
                       "F1-Score": f1_score(y_test, p, zero_division=0),
                       "FP": cms[nom][0][1], "FN": cms[nom][1][0], "Prédit « retard »": p.mean()})
    return pd.DataFrame(lignes), cms, len(y_train), len(y_test), int(y_test.sum())


modele = charger_modele()
brut, df = charger_brut()
TAUX = df["retard"].mean()
aeroports = sorted(set(df["origin"]) | set(df["dest"]))
villes = {**dict(zip(df["dest"], df["dest_city_name"])), **dict(zip(df["origin"], df["origin_city_name"]))}
trajets = df.groupby(["origin", "dest"])[["distance", "crs_elapsed_time"]].median()

# ------------------------------------------------------------------ Barre latérale
with st.sidebar:
    st.markdown('<div style="font-size:1.6rem;font-weight:700">✈️ Aero<span class="gold">Prévision</span></div>'
                '<div style="color:#8fa3c4;font-size:.85rem;margin-bottom:14px">Prévision du risque de retard</div>',
                unsafe_allow_html=True)
    page = st.radio("Navigation", ["🎯 Prédiction", "📊 Comparaison des modèles",
                                   "🧬 De la donnée brute au modèle", "📈 Analyse des données"],
                    label_visibility="collapsed")


# ================================================================== PAGE 1 : PRÉDICTION
def vol_brut(date, compagnie, origine, destination, dep, arr, distance, duree):
    return pd.DataFrame([{"month": date.month, "day_of_month": date.day, "day_of_week": date.isoweekday(),
                          "crs_dep_time": dep, "crs_arr_time": arr, "crs_elapsed_time": float(duree),
                          "distance": float(distance), "op_unique_carrier": compagnie,
                          "origin": origine, "dest": destination}])


def facteur(nom, valeur, taux, n):
    haut = taux > TAUX
    badge = f'<span class="badge {"haut" if haut else "bas"}">{pct(taux, 0)} {"▲" if haut else "▼"}</span>'
    nombre = f"{n:,}".replace(",", " ")
    return (f'<div class="facteur"><div><div class="nom">{nom}</div><div class="val">{valeur}</div></div>'
            f'<div style="text-align:right">{badge}<div class="nom">{nombre} vols</div></div></div>')


def page_prediction():
    hero("Votre vol sera-t-il <span class='gold'>à l'heure</span> ?",
         "Saisissez un vol : le modèle estime le risque d'un retard au départ de 15 minutes ou plus.")

    with st.form("vol"):
        c1, c2, c3 = st.columns(3)
        date = c1.date_input("Date du vol", datetime.date(2024, 7, 15),
                             min_value=datetime.date(2024, 1, 1), max_value=datetime.date(2024, 12, 31))
        compagnie = c2.selectbox("Compagnie", list(COMPAGNIES), format_func=lambda c: COMPAGNIES[c],
                                 index=list(COMPAGNIES).index("DL"))
        depart = c3.time_input("Départ prévu", datetime.time(6, 0))
        origine = c1.selectbox("Aéroport de départ", aeroports, index=aeroports.index("ATL"),
                               format_func=lambda a: f"{a} — {villes.get(a, '')}")
        destination = c2.selectbox("Aéroport d'arrivée", aeroports, index=aeroports.index("LGA"),
                                   format_func=lambda a: f"{a} — {villes.get(a, '')}")
        arrivee = c3.time_input("Arrivée prévue", datetime.time(8, 0))
        envoye = st.form_submit_button("✈️  Prédire le risque de retard", type="primary", width="stretch")

    if not envoye:
        st.info("Remplissez le vol puis cliquez sur **Prédire**.")
        return
    if origine == destination:
        st.error("Le départ et l'arrivée doivent être différents.")
        return

    connu = (origine, destination) in trajets.index
    if connu:
        distance, duree = trajets.loc[(origine, destination)]
    else:
        distance, duree = 700.0, 130.0
        st.warning("Ce trajet n'existe pas dans les données 2024 : distance (700 miles) et durée (130 min) "
                   "estimées. Résultat à prendre avec prudence.")

    dep = depart.hour * 100 + depart.minute
    arr = arrivee.hour * 100 + arrivee.minute
    vol = vol_brut(date, compagnie, origine, destination, dep, arr, distance, duree)
    X = encoder(vol)
    retard = bool(modele.predict(X)[0])                 # décision du modèle (comme la cellule 8 du notebook)
    p = modele.predict_proba(X)[0, 1]                   # probabilité de retard
    limite = 0.45 <= p <= 0.55
    confiance = "⚖️ Cas limite : proche du seuil de 50 %" if limite else "Confiance élevée"

    g, d = st.columns([1, 1.15])
    with g:
        st.markdown(f"""
<div class="pass">
  <div class="top"><span>CARTE D'EMBARQUEMENT</span><span>{COMPAGNIES[compagnie].upper()}</span></div>
  <div class="route"><span class="code">{origine}</span><span class="plane">- - - ✈ - - -</span><span class="code">{destination}</span></div>
  <div class="ville"><span>{villes.get(origine, '')}</span><span>{villes.get(destination, '')}</span></div>
  <div class="info">
    <span>Date<b>{date.strftime('%d/%m/%Y')}</b></span>
    <span>Départ<b>{depart.strftime('%H:%M')}</b></span>
    <span>Arrivée<b>{arrivee.strftime('%H:%M')}</b></span>
    <span>Risque<b>{pct(p)}</b></span>
  </div>
  <div class="stamp {'retard' if retard else 'heure'}">{'⚠️ RETARD PROBABLE' if retard else '✅ À L’HEURE'}
    <small>{confiance}</small></div>
</div>""", unsafe_allow_html=True)
        jauge = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, number={"suffix": " %", "valueformat": ".1f"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": ROUGE if retard else VERT},
                   "steps": [{"range": [0, 45], "color": "#123d2a"}, {"range": [45, 55], "color": "#3d3512"},
                             {"range": [55, 100], "color": "#4a1c1c"}],
                   "threshold": {"line": {"color": OR, "width": 4}, "value": 50}}))
        jauge.update_traces(number={"font": {"color": "#13213d"}})
        sombre(jauge, 240)
        st.plotly_chart(jauge, width="stretch")
        st.caption("Probabilité = moyenne des 100 arbres du Random Forest. Trait doré = seuil 50 %. "
                   "Zone jaune (45 %–55 %) = cas limite.")

    with d:
        section("🔎 Pourquoi ? L'historique des 9 878 vols de 2024")
        st.caption(f"Taux de retard observé pour chaque caractéristique du vol, comparé à la moyenne "
                   f"({pct(TAUX)}). ▲ plus risqué que la moyenne, ▼ moins risqué.")
        h = depart.hour
        blocs = []
        for nom, valeur, masque in [
            ("Compagnie", COMPAGNIES[compagnie], df["op_unique_carrier"] == compagnie),
            ("Période de départ", PERIODES[periode(h)], df["periode"] == periode(h)),
            ("Mois", MOIS[date.month - 1], df["month"] == date.month),
            ("Jour de la semaine", JOURS[date.isoweekday() - 1], df["day_of_week"] == date.isoweekday()),
            ("Aéroport de départ", f"{origine} — {villes.get(origine, '')}", df["origin"] == origine),
        ]:
            sous = df.loc[masque, "retard"]
            if len(sous):
                blocs.append(facteur(nom, valeur, sous.mean(), len(sous)))
        st.markdown("".join(blocs), unsafe_allow_html=True)

    # Simulateur : le même vol (même écart départ -> arrivée) à d'autres heures de départ
    section("🕐 Et si je partais à une autre heure ?")
    ecart = (arrivee.hour * 60 + arrivee.minute - depart.hour * 60 - depart.minute) % 1440
    heures = list(range(5, 24))
    lignes = []
    for hh in heures:
        a = hh * 60 + depart.minute + ecart
        lignes.append(vol_brut(date, compagnie, origine, destination, hh * 100 + depart.minute,
                               (a // 60 % 24) * 100 + a % 60, distance, duree))
    Xs = encoder(pd.concat(lignes, ignore_index=True))
    risques = modele.predict_proba(Xs)[:, 1]
    decisions = modele.predict(Xs)
    sim = pd.DataFrame({"Heure": [f"{hh:02d}h{depart.minute:02d}" for hh in heures], "Risque": risques,
                        "Décision": np.where(decisions == 1, "Retard probable", "À l'heure")})
    fig = px.bar(sim, x="Heure", y="Risque", color="Décision",
                 color_discrete_map={"Retard probable": ROUGE, "À l'heure": VERT},
                 title="Risque de retard du même vol selon l'heure de départ")
    fig.add_hline(y=0.5, line_dash="dash", line_color=OR, annotation_text="seuil 50 %")
    fig.update_xaxes(categoryorder="array", categoryarray=list(sim["Heure"]))   # heures dans l'ordre
    sombre(fig, 320).update_layout(yaxis_tickformat=".0%", yaxis_range=[0, 1], legend_title="", xaxis_title="")
    st.plotly_chart(fig, width="stretch")
    i = int(np.argmin(risques))
    st.success(f"💡 Heure de départ la moins risquée pour ce vol : **{sim['Heure'][i]}** "
               f"(risque {pct(risques[i])}).")
    st.caption(f"Pour chaque heure, on garde le même écart entre départ et arrivée ({ecart // 60} h {ecart % 60:02d}).")

    with st.expander("⚙️ Voir ce que reçoit le modèle (10 informations → 132 colonnes)"):
        a, b = st.columns(2)
        a.markdown("**Vol saisi (+ distance et durée du trajet)**")
        a.dataframe(vol.T.rename(columns={0: "valeur"}).astype(str), width="stretch")
        b.markdown("**Colonnes non nulles envoyées au modèle**")
        b.dataframe(X.T[X.T[0] != 0].rename(columns={0: "valeur"}).round(4), width="stretch", height=430)


# ================================================================== PAGE 2 : COMPARAISON
def page_modeles():
    tableau, cms, n_train, n_test, n_retard = evaluer()
    hero("Comparaison des <span class='gold'>modèles</span>",
         "Les 4 modèles des étudiants 4-5 et le modèle déployé, appris sur les mêmes "
         + f"{n_train:,}".replace(",", " ") + " vols (train.xlsx) et évalués sur les mêmes "
         + f"{n_test:,}".replace(",", " ") + " vols (test.xlsx).")

    identiques = all(cms[n] == ATTENDU[n] for n in ATTENDU)
    if identiques:
        st.markdown('<div class="ok">✔ Les 4 matrices de confusion sont identiques à celles du notebook des '
                    'étudiants 4-5 : ce sont bien leurs modèles.</div>', unsafe_allow_html=True)
    else:
        st.error("Attention : résultats différents du notebook des étudiants 4-5.")

    section("🏆 Tableau comparatif (classé par F1-Score, comme les étudiants 4-5)")
    t = tableau.sort_values("F1-Score", ascending=False)
    st.dataframe(t.style.format({c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1-Score"]}
                                | {"Prédit « retard »": lambda v: pct(v)})
                 .apply(lambda r: ["background-color:#fbf0c9;font-weight:600" if r["Modèle"] == DEPLOYE else ""] * len(r), axis=1),
                 hide_index=True, width="stretch")
    st.caption(f"Accuracy de référence (toujours « à l'heure ») : {1 - n_retard / n_test:.4f}. "
               "Aucun modèle ne la dépasse : l'accuracy n'est pas adaptée aux classes déséquilibrées, "
               "d'où le choix par F1-Score.")

    fig = px.bar(t, x="Modèle", y=["Recall", "Precision", "F1-Score"], barmode="group",
                 color_discrete_sequence=[OR, BLEU, VERT], title="Recall, Precision et F1-Score")
    sombre(fig, 330).update_layout(yaxis_tickformat=".0%", legend_title="", xaxis_title="", yaxis_title="")
    st.plotly_chart(fig, width="stretch")

    section("🔧 Ce qui change entre leur Random Forest et le modèle déployé")
    st.code("# Étudiants 4-5 (cellule 6)\nRandomForestClassifier(random_state=42)\n\n"
            "# Modèle déployé : le même + 2 paramètres\nRandomForestClassifier(random_state=42,\n"
            "                       class_weight='balanced',   # le déséquilibre 79 % / 21 % est compensé\n"
            "                       min_samples_leaf=5)        # au moins 5 vols par feuille", language="python")

    g, d = st.columns(2)
    g.plotly_chart(matrice(cms["Random Forest"], "Random Forest des étudiants 4-5"), width="stretch")
    d.plotly_chart(matrice(cms[DEPLOYE], "Modèle déployé (Random Forest + paramétrage)"), width="stretch")
    r4 = cms["Random Forest"][1][1]
    r6 = cms[DEPLOYE][1][1]
    st.info(f"Retards détectés : **{r4}** → **{r6}** sur {n_retard}. "
            f"Naive Bayes, meilleur F1 des étudiants 4-5, prédit « retard » pour "
            f"{pct(tableau.set_index('Modèle').loc['Naive Bayes', 'Prédit « retard »'])} des vols, "
            f"alors que seulement {pct(n_retard / n_test)} sont réellement en retard.")

    with st.expander("Voir les 4 matrices de confusion des étudiants 4-5"):
        cols = st.columns(4)
        for c, nom in zip(cols, ATTENDU):
            c.plotly_chart(matrice(cms[nom], nom, 280).update_layout(font=dict(size=10)), width="stretch")

    section("🌳 Ce qui compte le plus pour le modèle déployé")
    imp = pd.Series(modele.feature_importances_, index=modele.feature_names_in_)
    noms = {"crs_dep_minutes": "Heure de départ", "crs_arr_minutes": "Heure d'arrivée",
            "day_of_month": "Jour du mois", "month": "Mois", "day_of_week": "Jour de la semaine",
            "crs_elapsed_time": "Durée prévue", "distance": "Distance",
            "origin_freq": "Trafic de l'aéroport de départ", "dest_freq": "Trafic de l'aéroport d'arrivée"}
    groupe = imp.groupby(lambda c: "Compagnie" if c.startswith("op_unique") else
                         "État de départ" if c.startswith("origin_state") else
                         "État d'arrivée" if c.startswith("dest_state") else
                         "Période de la journée" if c.startswith("period") else noms[c]).sum().sort_values()
    fi = px.bar(groupe, orientation="h", color_discrete_sequence=[OR])
    sombre(fi, 380).update_layout(showlegend=False, xaxis_tickformat=".0%", xaxis_title="Importance",
                                  yaxis_title="")
    st.plotly_chart(fi, width="stretch")


# ================================================================== PAGE 3 : DONNÉE BRUTE → MODÈLE
def page_donnees():
    hero("De la donnée brute <span class='gold'>au modèle</span>",
         "Comment un vol devient les 132 colonnes de train.xlsx, et pourquoi l'application est fiable.")
    _, _, n_train, n_test, _ = evaluer()
    n_annules = int(brut["cancelled"].sum())

    a, b, c, e = st.columns(4)
    a.metric("Vols bruts", f"{len(brut):,}".replace(",", " "))
    b.metric("Vols annulés retirés", n_annules)
    c.metric("train.xlsx", f"{n_train:,}".replace(",", " "))
    e.metric("test.xlsx", f"{n_test:,}".replace(",", " "))

    section("🧭 Les étapes de la préparation")
    n = lambda x: f"{x:,}".replace(",", " ")
    for titre, texte in [
        ("1. Nettoyage", f"{n(len(brut))} vols − {n_annules} vols annulés = <b>{n(len(df))}</b> vols "
                         f"= {n(n_train)} (train) + {n(n_test)} (test)."),
        ("2. Cible delay_risk", f"1 si le départ a été retardé de <b>15 minutes ou plus</b> (dep_delay ≥ 15), "
                                f"sinon 0 → {n(int(df['retard'].sum()))} vols en retard ({pct(TAUX)})."),
        ("3. Heures", "crs_dep_time et crs_arr_time (format HHMM) → minutes depuis minuit : "
                      "crs_dep_minutes, crs_arr_minutes."),
        ("4. Période de la journée", "period_night (0h–5h), period_morning (6h–11h), "
                                     "period_afternoon (12h–17h), period_evening (18h–23h)."),
        ("5. Trafic des aéroports", "origin_freq et dest_freq = nombre de vols de l'aéroport dans train.xlsx."),
        ("6. StandardScaler", "Les 13 colonnes numériques sont centrées-réduites (moyenne 0, écart-type 1), "
                              "avec la moyenne et l'écart-type de train.xlsx."),
        ("7. One-Hot", "15 colonnes pour la compagnie + 52 pour l'État de départ + 52 pour l'État d'arrivée."),
    ]:
        st.markdown(f'<div class="etape"><b>{titre}</b><br>{texte}</div>', unsafe_allow_html=True)

    section("✔ Vérification")
    st.markdown('<div class="ok">En appliquant ces étapes aux 9 878 vols du fichier brut, on retrouve exactement '
                'les 9 878 lignes de train.xlsx + test.xlsx (132 colonnes + delay_risk). '
                'L\'application transforme donc un vol saisi exactement comme les données d\'apprentissage.</div>',
                unsafe_allow_html=True)

    g, d = st.columns(2)
    repart = pd.DataFrame({"Bloc": ["Numériques (standardisées)", "Compagnie (One-Hot)",
                                    "État de départ (One-Hot)", "État d'arrivée (One-Hot)"],
                           "Colonnes": [sum(not x.startswith(("op_unique", "origin_state", "dest_state")) for x in COLS),
                                        sum(x.startswith("op_unique") for x in COLS),
                                        sum(x.startswith("origin_state") for x in COLS),
                                        sum(x.startswith("dest_state") for x in COLS)]})
    fig = px.pie(repart, names="Bloc", values="Colonnes", hole=0.55, title=f"Les {len(COLS)} colonnes du modèle",
                 color_discrete_sequence=[OR, BLEU, VERT, "#a569bd"])
    fig.update_traces(textinfo="value")
    g.plotly_chart(sombre(fig, 340), width="stretch")
    sc = pd.DataFrame([{"Colonne": c, "Moyenne (train)": round(m, 2), "Écart-type (train)": round(s, 2)}
                       for c, (m, s) in R["scal"].items()])
    d.markdown("**Paramètres du StandardScaler (appris sur train.xlsx)**")
    d.dataframe(sc, hide_index=True, width="stretch", height=330)
    d.caption("origin_freq et dest_freq (les 2 autres colonnes numériques) sont standardisées de la même façon.")

    section("🔬 Exemple : un vol réel du fichier brut")
    ex = df.iloc[[0]]
    brut_cols = ["month", "day_of_month", "day_of_week", "crs_dep_time", "crs_arr_time", "crs_elapsed_time",
                 "distance", "op_unique_carrier", "origin", "dest"]
    Xe = encoder(ex[brut_cols])
    a, b = st.columns(2)
    a.markdown("**Avant : 10 informations**")
    a.dataframe(ex[brut_cols].T.rename(columns={ex.index[0]: "valeur"}).astype(str), width="stretch")
    b.markdown("**Après : colonnes non nulles (sur 132)**")
    b.dataframe(Xe.T[Xe.T.iloc[:, 0] != 0].set_axis(["valeur"], axis=1).round(4), width="stretch", height=390)


# ================================================================== PAGE 4 : ANALYSE
def page_analyse():
    hero("Analyse des <span class='gold'>données</span>",
         "Ce que montrent les 9 878 vols de 2024 : quand et avec qui le risque de retard est le plus élevé.")
    a, b, c, e = st.columns(4)
    a.metric("Vols analysés", f"{len(df):,}".replace(",", " "))
    b.metric("Taux de retard", pct(TAUX))
    c.metric("Compagnies", df["op_unique_carrier"].nunique())
    e.metric("Aéroports", len(aeroports))

    def barres(serie, titre, etiquettes=None, horizontal=False):
        t = serie.reset_index()
        t.columns = ["x", "taux"]
        if etiquettes:
            t["x"] = t["x"].map(etiquettes)
        fig = px.bar(t, x="taux" if horizontal else "x", y="x" if horizontal else "taux",
                     orientation="h" if horizontal else "v", title=titre, color_discrete_sequence=[OR])
        if horizontal:
            fig.add_vline(x=TAUX, line_dash="dash", line_color=ROUGE)
            fig.update_layout(xaxis_tickformat=".0%", yaxis_title="", xaxis_title="Taux de retard")
        else:
            fig.add_hline(y=TAUX, line_dash="dash", line_color=ROUGE,
                          annotation_text=f"moyenne {pct(TAUX)}", annotation_position="top left")
            fig.update_layout(yaxis_tickformat=".0%", xaxis_title="", yaxis_title="Taux de retard")
        return sombre(fig)

    g, d = st.columns(2)
    g.plotly_chart(barres(df.query("heure >= 5").groupby("heure")["retard"].mean(),
                          "Par heure de départ (5h–23h)"), width="stretch")
    d.plotly_chart(barres(df.groupby("month")["retard"].mean(), "Par mois",
                          dict(enumerate(["Janv", "Févr", "Mars", "Avr", "Mai", "Juin", "Juil", "Août", "Sept", "Oct",
                                         "Nov", "Déc"], 1))), width="stretch")
    g, d = st.columns(2)
    g.plotly_chart(barres(df.groupby("op_unique_carrier")["retard"].mean().sort_values(), "Par compagnie",
                          COMPAGNIES, horizontal=True), width="stretch")
    d.plotly_chart(barres(df.groupby("day_of_week")["retard"].mean(), "Par jour de la semaine",
                          {i + 1: j[:3] for i, j in enumerate(JOURS)}), width="stretch")
    st.caption("Ligne rouge = taux moyen. Retard = départ retardé de 15 minutes ou plus (delay_risk).")


{"🎯 Prédiction": page_prediction,
 "📊 Comparaison des modèles": page_modeles,
 "🧬 De la donnée brute au modèle": page_donnees,
 "📈 Analyse des données": page_analyse}[page]()
