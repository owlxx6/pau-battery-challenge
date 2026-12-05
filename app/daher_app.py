"""Application de démonstration Daher : prévision de l'état de santé (SoH) de batteries avec le modèle power_law.

Lancer depuis la racine du dépôt : streamlit run app/daher_app.py

Lecture seule : le modèle soumis (submissions_final/power_law), les résultats (results/defence, results/overestimation,
results/forecast/cv) et les cellules de validation v1/v2 (data/valid). Rien n'est écrit, aucun entraînement.
"""
import json
import re
import types
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "submissions_final" / "power_law" / "submission.py"
DEFENCE = ROOT / "results" / "defence"
BIAS = ROOT / "results" / "overestimation"
CV_DIR = ROOT / "results" / "forecast" / "cv"
VALID = ROOT / "data" / "valid"

BLEU, GRIS, ROUGE, VERT, ORANGE = "#1f77b4", "0.6", "#d62728", "#2ca02c", "#ff7f0e"
MODELES = {"mean_rate": "Référence (mean_rate)", "power_law": "Loi de puissance (power_law)", "hybrid": "Hybride (hybrid)"}
SPLITS = {"v1": "Jeu v1 (26 cellules)", "v2": "Jeu v2 (16 cellules)"}

st.set_page_config(page_title="Prévision de santé de batterie", layout="wide")


# ---------------------------------------------------------------- utilitaires
def fr(value: float, digits: int = 2) -> str:
    """Nombre au format français (virgule décimale)."""
    return "n/d" if value is None or pd.isna(value) else f"{value:.{digits}f}".replace(".", ",")


def manquant(chemin: Path, quoi: str) -> None:
    st.warning(f"Fichier introuvable : {quoi} ({chemin.relative_to(ROOT).as_posix()}). Cette partie ne peut pas être affichée.")


@st.cache_data
def lire_csv(chemin: str) -> pd.DataFrame | None:
    path = Path(chemin)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def ligne(df: pd.DataFrame, **criteres) -> pd.Series | None:
    masque = pd.Series(True, index=df.index)
    for colonne, valeur in criteres.items():
        masque &= df[colonne] == valeur
    return df[masque].iloc[0] if masque.any() else None


@st.cache_data
def scores_officiels() -> pd.DataFrame | None:
    return lire_csv(str(DEFENCE / "official_scores.csv"))


# ---------------------------------------------------------------- modèle soumis (lecture seule)
@st.cache_resource
def charger_modele_soumis():
    """Exécute submission.py en mémoire, sans le modifier ni créer de fichier .pyc dans submissions_final."""
    source = SUBMISSION.read_text(encoding="utf-8")
    module = types.ModuleType("power_law_submission")
    module.__file__ = str(SUBMISSION)  # load_model() lit weights.json à côté de ce fichier
    exec(compile(source, str(SUBMISSION), "exec"), module.__dict__)
    return module


@st.cache_data
def cellules_validation(jeu: str) -> pd.DataFrame | None:
    path = VALID / jeu / "test.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    return df.sort_values(["cell_id", "point_index"]).reset_index(drop=True)


def nom_domaine(domain_id: str) -> str:
    return domain_id.removeprefix("domain_")[:4]


@st.cache_data
def prevision(jeu: str, cell_id: str, ligne_origine: int) -> dict:
    """Prévision du modèle soumis pour une cellule, avec l'historique jusqu'à la ligne d'origine seulement."""
    module = charger_modele_soumis()
    df = cellules_validation(jeu)
    cellule = df[df.cell_id == cell_id].reset_index(drop=True)
    historique = cellule.iloc[: ligne_origine + 1].drop(columns=["soh_pct"])
    futur = cellule.iloc[ligne_origine + 1:]
    modele = module.load_model()
    cibles = futur.EFC.to_numpy(float)
    predit = module.predict(modele, historique, cibles) if len(cibles) else np.array([])
    cache = modele.cache
    log_b, c = module.posterior(modele, cache)
    e, s = cache.checkups()
    # Part de l'a priori : précision de l'a priori / (précision de l'a priori + précision apportée par les check-ups).
    descripteur = cache.descriptor()
    moyenne, covariance = modele.prior.theta_prior(descripteur)
    precision_prior = np.linalg.inv(covariance * modele.strength)
    bruit = modele.noise_scale * max(modele.prior.noise_prior(descripteur), 1e-4)
    if len(e):
        X = np.c_[np.ones(len(e)), np.log(np.maximum(e, 1.0))]
        precision_donnees = X.T @ X / bruit
    else:
        precision_donnees = np.zeros((2, 2))
    part_prior = float(np.trace(precision_prior) / (np.trace(precision_prior) + np.trace(precision_donnees)))
    ancre_e, ancre_s = cache.anchor()
    return {"efc_futur": cibles, "soh_predit": predit, "b": float(np.exp(log_b)), "c": float(c), "n_checkups": int(len(e)),
            "checkups_e": e, "checkups_s": s, "ancre": (float(ancre_e), float(ancre_s)), "part_prior": part_prior}


# ---------------------------------------------------------------- pages
def page_accueil() -> None:
    st.title("Prévoir la santé d'une batterie")
    st.markdown(
        "**Le problème.** Une batterie perd de la capacité en vieillissant. Son état de santé (SoH, en %) part de 100 % et baisse.\n\n"
        "**Ce qu'on prédit.** À partir de ce qu'on sait de la batterie à un instant donné, on prévoit son SoH plus tard, "
        "quand elle aura fait plus de cycles. L'unité de vieillissement est l'EFC (cycle équivalent plein).\n\n"
        "**Notre approche.** Une loi de puissance, SoH = 100 − b × EFC^c, ajustée sur les mesures de la batterie (les check-ups) "
        "et guidée par le comportement de batteries qui ont été utilisées de la même façon."
    )
    scores, frugalite = scores_officiels(), lire_csv(str(DEFENCE / "frugality.csv"))
    if scores is None:
        manquant(DEFENCE / "official_scores.csv", "scores officiels")
        return
    pl, ref = ligne(scores, model="power_law", split="v2"), ligne(scores, model="mean_rate", split="v2")
    colonnes = st.columns(4)
    if pl is not None:
        colonnes[0].metric("Erreur v2 (pts de SoH)", fr(pl.official_mae), help="MAE : écart moyen en valeur absolue entre le SoH prévu et le SoH réel, en points de pourcentage.")
        if ref is not None:
            colonnes[1].metric("Erreur divisée par", fr(ref.official_mae / pl.official_mae, 1), help=f"La référence simple (mean_rate) se trompe de {fr(ref.official_mae)} points sur v2.")
    pl_frugal = ligne(frugalite, model="power_law") if frugalite is not None else None
    if pl_frugal is not None:
        colonnes[2].metric("Entraînement",f"{fr(pl_frugal.train_wall_s, 0)} s")
        colonnes[3].metric("Taille du modèle", f"{fr(pl_frugal.weights_kb, 0)} Ko")
    else:
        manquant(DEFENCE / "frugality.csv", "table de sobriété")
    st.caption("Jeu v2 : 16 cellules gardées de côté pour la validation. L'erreur de la référence est comparée à celle de power_law sur le même jeu.")


def page_prevision() -> None:
    st.title("Prévision interactive")
    if not SUBMISSION.exists():
        manquant(SUBMISSION, "modèle soumis")
        return
    jeu = st.sidebar.radio("Jeu de validation", list(SPLITS), format_func=SPLITS.get, key="jeu")
    df = cellules_validation(jeu)
    if df is None:
        manquant(VALID / jeu / "test.parquet", "cellules de validation")
        return
    cellules = df.groupby("cell_id").agg(domaine=("domain_id", "first"), points=("EFC", "size")).reset_index()
    etiquettes = {r.cell_id: f"Cellule {i + 1} · domaine {nom_domaine(r.domaine)} · {r.points} points" for i, r in cellules.iterrows()}
    cell_id = st.selectbox("Batterie", list(etiquettes), format_func=etiquettes.get)
    cellule = df[df.cell_id == cell_id].reset_index(drop=True)
    efc = cellule.EFC.to_numpy(float)
    bas, haut = float(efc[min(20, len(efc) - 2)]), float(efc[-2])
    origine_efc = st.slider("Jusqu'où on connaît la batterie (EFC)", bas, haut, float(bas + 0.25 * (haut - bas)), step=10.0)
    ligne_origine = int(np.clip(np.searchsorted(efc, origine_efc, side="right") - 1, 0, len(efc) - 2))
    try:
        res = prevision(jeu, cell_id, ligne_origine)
    except Exception as erreur:
        st.error(f"Impossible de calculer la prévision : {type(erreur).__name__}: {erreur}")
        return

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(efc, cellule.soh_pct, color=GRIS, lw=1.5, label="SoH réel (jamais montré au modèle après l'origine)")
    if res["n_checkups"]:
        ax.scatter(res["checkups_e"], res["checkups_s"], color="black", s=18, zorder=3, label="Check-ups connus (mesures de capacité)")
    ax.plot(res["efc_futur"], res["soh_predit"], color=BLEU, lw=2.2, label="Prévision du modèle")
    ax.scatter([res["ancre"][0]], [res["ancre"][1]], color=ORANGE, s=90, marker="D", zorder=4, label="Dernier check-up (point de départ de la prévision)")
    ax.axvline(efc[ligne_origine], color="0.3", ls=":", lw=1)
    ax.set_xlabel("Vieillissement (EFC, cycles équivalents pleins)")
    ax.set_ylabel("État de santé SoH (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    st.pyplot(fig, clear_figure=True)
    st.caption("Ligne pointillée : l'instant où l'on s'arrête de connaître la batterie. À sa droite, la courbe bleue est une vraie prévision à comparer au SoH réel en gris.")

    part = res["part_prior"]
    # Seuils relatifs : le modèle fait volontairement très confiance à l'a priori (la part reste entre 70 % et 100 % sur les jeux v1/v2).
    niveau = f"{'forte' if part > 0.97 else 'moyenne' if part > 0.90 else 'faible'} ({fr(100 * part, 0)} %)"
    erreur_future = float(np.mean(np.abs(res["soh_predit"] - cellule.soh_pct.to_numpy(float)[ligne_origine + 1:]))) if len(res["soh_predit"]) else float("nan")
    st.markdown(
        f"**b = {fr(res['b'], 4)}, c = {fr(res['c'], 3)}, nombre de check-ups = {res['n_checkups']}, part de l'a priori = {niveau}.**  \n"
        f"Erreur moyenne sur cette prévision : {fr(erreur_future)} points de SoH."
    )
    st.caption("b et c décrivent la courbe SoH = 100 − b × EFC^c. L'a priori est ce que l'on sait de batteries utilisées de la même façon : "
               "forte quand on a peu de check-ups, plus faible quand les mesures de la batterie s'accumulent. Le pourcentage est la part de confiance "
               "accordée à l'a priori dans l'ajustement ; il reste élevé car le modèle s'appuie volontairement beaucoup dessus. "
               "Seuils : forte au-dessus de 97 %, moyenne entre 90 et 97 %, faible en dessous.")


def parser_cv() -> dict | None:
    """Ligne power_law du rapport de validation croisée (v1, v2, CV, LODO) et dispersion entre plis."""
    path = CV_DIR / "report.txt"
    if not path.exists():
        return None
    for texte in path.read_text(encoding="utf-8").splitlines():
        if texte.startswith("power_law "):
            valeurs = [float(v) for v in re.findall(r"-?\d+\.\d+", texte)]
            if len(valeurs) >= 10:
                resultat = {"cv": valeurs[2], "lodo": valeurs[9], "lodo_domaines": valeurs[6:9]}
                plis = [json.loads(p.read_text(encoding="utf-8")).get("mae") for p in sorted((CV_DIR / "results").glob("power_law__cv_s*_f*.json"))]
                plis = [p for p in plis if p is not None]
                resultat["ecart_plis"] = float(np.std(plis, ddof=1)) if len(plis) > 1 else None
                resultat["n_plis"] = len(plis)
                return resultat
    return None


def page_scores() -> None:
    st.title("Scores")
    scores = scores_officiels()
    if scores is None:
        manquant(DEFENCE / "official_scores.csv", "scores officiels")
        return
    st.subheader("Erreur sur les jeux de validation (plus bas = mieux)")
    fig, ax = plt.subplots(figsize=(8, 4))
    largeur = 0.25
    for i, (modele, nom) in enumerate(MODELES.items()):
        valeurs = [ligne(scores, model=modele, split=s) for s in SPLITS]
        hauteurs = [v.official_mae if v is not None else np.nan for v in valeurs]
        barres = ax.bar(np.arange(2) + (i - 1) * largeur, hauteurs, largeur, label=nom, color=[GRIS, BLEU, VERT][i])
        ax.bar_label(barres, labels=[fr(h) for h in hauteurs], fontsize=8, padding=2)
    ax.set_xticks(range(2), [SPLITS[s] for s in SPLITS])
    ax.set_ylabel("Erreur moyenne (points de SoH)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    st.pyplot(fig, clear_figure=True)
    st.markdown(
        "- **Référence (mean_rate)** : suppose que la batterie perd son SoH à vitesse constante, sans rien apprendre. Elle sert de repère.\n"
        "- **power_law** : le modèle soumis. Il se trompe environ 6 fois moins que la référence.\n"
        "- **hybrid** : power_law corrigé par un apprentissage. Meilleur sur v1, un peu moins bon sur v2 (voir le tableau)."
    )
    tableau = scores.pivot(index="model", columns="split", values="official_mae").reindex(list(MODELES))
    tableau.index = [MODELES[m] for m in tableau.index]
    tableau.columns = [f"Erreur {SPLITS.get(c, c)} (points de SoH)" for c in tableau.columns]
    st.dataframe(tableau.map(lambda v: fr(v, 4)), use_container_width=True)

    st.subheader("Solidité : validation croisée et domaine inconnu")
    cv = parser_cv()
    if cv is None:
        manquant(CV_DIR / "report.txt", "rapport de validation croisée")
        return
    c1, c2 = st.columns(2)
    ecart = f" (écart-type entre plis : {fr(cv['ecart_plis'], 1)})" if cv["ecart_plis"] is not None else ""
    c1.metric("Validation croisée (CV)", f"{fr(cv['cv'], 1)} points de SoH")
    c1.caption(f"Des cellules sont cachées au hasard, le modèle est entraîné sur les autres, puis testé sur elles. 5 plis × 3 tirages{ecart}. "
               "Mesure la stabilité du score.")
    c2.metric("Domaine inconnu (LODO)", f"{fr(cv['lodo'], 1)} points de SoH")
    c2.caption(f"On retire un type de batterie entier (domaine) et on teste dessus. Par domaine : b346 {fr(cv['lodo_domaines'][0], 1)}, "
               f"d18b {fr(cv['lodo_domaines'][1], 1)}, e304 {fr(cv['lodo_domaines'][2], 1)}. Sur un type jamais vu, il faut s'attendre à une erreur plus forte.")


def page_securite() -> None:
    st.title("Sécurité : le modèle surestime-t-il ?")
    st.markdown("Une **surestimation** (erreur positive) veut dire que le modèle croit la batterie en meilleure santé qu'elle ne l'est. "
                "C'est l'erreur la plus risquée.")
    bias = lire_csv(str(BIAS / "bias_breakdown.csv"))
    if bias is None:
        manquant(BIAS / "bias_breakdown.csv", "étude de la surestimation")
        return
    jeux = {"CV": "Validation croisée", "v1": "Jeu v1", "v2": "Jeu v2"}
    jeu = st.radio("Jeu de validation", list(jeux), format_func=jeux.get, horizontal=True)
    choix = st.multiselect("Modèles", ["power_law", "hybrid"], default=["power_law"], format_func=lambda m: MODELES[m])
    horizon = bias[(bias.dimension == "horizon") & (bias.set == jeu) & (bias.model.isin(choix))]
    if horizon.empty:
        st.info("Aucune donnée pour cette sélection.")
        return
    groupes = list(dict.fromkeys(horizon.group))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    largeur = 0.8 / max(len(choix), 1)
    for i, modele in enumerate(choix):
        d = horizon[horizon.model == modele].set_index("group").reindex(groupes)
        positions = np.arange(len(groupes)) + (i - (len(choix) - 1) / 2) * largeur
        ax1.bar(positions, d.mean_signed, largeur, label=MODELES[modele], color=[BLEU, VERT][i])
        ax2.bar(positions, d.over_gt5_pct, largeur, label=MODELES[modele], color=[BLEU, VERT][i])
    for ax, titre, unite in ((ax1, "Erreur moyenne signée", "points de SoH (> 0 : surestimation)"), (ax2, "Surestimations de plus de 5 points", "% des prévisions")):
        ax.set_xticks(range(len(groupes)), groupes)
        ax.set_xlabel("Distance prévue après le dernier check-up (EFC)")
        ax.set_ylabel(unite)
        ax.set_title(titre, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    ax1.axhline(0, color="0.3", lw=0.8)
    ax1.legend(frameon=False, fontsize=8)
    st.pyplot(fig, clear_figure=True)
    st.error("Au-delà de ~1000 EFC, remesurer : plus on prévoit loin, plus l'erreur et le risque de surestimation augmentent. "
             "Un nouveau check-up remet la prévision sur de bons rails.")
    st.caption("Chaque groupe regroupe les prévisions faites à cette distance du dernier check-up. Le dernier groupe de la validation croisée "
               "(plus de 1500 EFC) est celui où plus de 30 % des prévisions surestiment de plus de 5 points.")


def page_sobriete() -> None:
    st.title("Sobriété")
    frugalite = lire_csv(str(DEFENCE / "frugality.csv"))
    if frugalite is None:
        manquant(DEFENCE / "frugality.csv", "table de sobriété")
        return
    colonnes = {
        "model": "Modèle", "weights_kb": "Taille des poids (Ko)", "code_kb": "Taille du code (Ko)", "train_wall_s": "Entraînement (s)",
        "train_wh_upper": "Énergie d'entraînement (Wh, borne haute)", "train_peak_ram_mb": "Mémoire max à l'entraînement (Mo)",
        "predict_v1_s": "Prédiction jeu v1 (s)", "predict_v2_s": "Prédiction jeu v2 (s)",
        "predict_v1_mwh_per_1000_forecasts_upper": "Énergie pour 1000 prévisions (mWh, borne haute)",
    }
    manquantes = [c for c in colonnes if c not in frugalite]
    if manquantes:
        st.warning(f"Colonnes absentes de frugality.csv : {', '.join(manquantes)}.")
        return
    tableau = frugalite[list(colonnes)].rename(columns=colonnes)
    tableau["Modèle"] = tableau["Modèle"].map(lambda m: MODELES.get(m, m))
    st.dataframe(tableau.set_index("Modèle").map(lambda v: fr(v, 3) if isinstance(v, float) else v), use_container_width=True)
    pl = ligne(frugalite, model="power_law")
    if pl is not None:
        st.success(f"Le modèle soumis (power_law) tient en {fr(pl.weights_kb, 0)} Ko, s'entraîne en {fr(pl.train_wall_s, 0)} s "
                   f"et consomme au plus {fr(pl.train_wh_upper, 2)} Wh pour s'entraîner.")
    st.caption("Les énergies sont des bornes hautes estimées à partir du temps de calcul et de la puissance du processeur, pas des mesures de prise. "
               "Le modèle hybride est plus précis sur v1 mais pèse 14 fois plus lourd et s'entraîne près de 4 fois plus longtemps.")


PAGES = {"Accueil": page_accueil, "Prévision interactive": page_prevision, "Scores": page_scores,
         "Sécurité": page_securite, "Sobriété": page_sobriete}
page = st.sidebar.radio("Navigation", list(PAGES))
PAGES[page]()
