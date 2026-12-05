"""Application de démonstration Daher : prévoir la santé d'une batterie avec le modèle power_law, pour un public non expert.

Lancer depuis la racine du dépôt : streamlit run app/daher_app.py

Lecture seule : le modèle soumis (submissions_candidates/power_law_kit_A_final : power_law + cellules publiques KIT dans l'a priori ;
repli sur submissions_final/power_law s'il manque), les résultats (results/kit_prior pour le modèle soumis), (results/defence, results/overestimation,
results/forecast/cv) et les batteries de validation v1/v2 (data/valid). Rien n'est écrit, aucun entraînement.
"""
import json
import re
import types
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_KIT = ROOT / "submissions_candidates" / "power_law_kit_A_final" / "submission.py"
SUBMISSION_V11 = ROOT / "submissions_final" / "power_law" / "submission.py"
AVEC_KIT = SUBMISSION_KIT.exists()
SUBMISSION = SUBMISSION_KIT if AVEC_KIT else SUBMISSION_V11
KIT = ROOT / "results" / "kit_prior"  # scores du modèle soumis : CV, LODO (summary.csv), v1 / v2 (official_scores_kit_A.csv)
DEFENCE = ROOT / "results" / "defence"
BIAS = ROOT / "results" / "overestimation"
CV_DIR = ROOT / "results" / "forecast" / "cv"
VALID = ROOT / "data" / "valid"

MODELES = {"mean_rate": "Méthode simple (référence)", "power_law": "Loi de puissance seule (v1.1)",
           "power_law_kit": "Notre modèle + données publiques (soumis)", "hybrid": "Modèle hybride"}
SOUMIS = "power_law_kit" if AVEC_KIT else "power_law"
SPLITS = {"v1": "Jeu de test v1 (26 batteries)", "v2": "Jeu de test v2 (16 batteries)"}
# Marge de sécurité : 80e centile de la surestimation (prévision - réel), en points de santé, par distance de prévision (validation croisée,
# batteries cachées pendant l'entraînement). Valeurs de results/overestimation/bias_margin_quantiles.csv, utilisées si le fichier manque.
CLASSES_HORIZON = ["0-50", "50-150", "150-300", "300-700", "700-1500", ">1500"]
BORNES_HORIZON = [50, 150, 300, 700, 1500]
MARGES_DEFAUT = [0.7, 1.2, 1.8, 2.3, 3.8, 8.5]
SEUIL_LOINTAIN = 1000  # cycles d'usage au-delà desquels on conseille de remesurer

st.set_page_config(page_title="Santé de batterie : prévision", layout="wide", initial_sidebar_state="collapsed")

# Thème clair demandé à Streamlit (pris en compte dès la première interaction) ; le CSS ci-dessous rend l'aspect clair dès le premier affichage.
try:
    from streamlit import config as _config
    for _cle, _valeur in {"theme.base": "light", "theme.primaryColor": "#0071e3", "theme.backgroundColor": "#fbfbfd",
                          "theme.secondaryBackgroundColor": "#f5f5f7", "theme.textColor": "#1d1d1f"}.items():
        _config.set_option(_cle, _valeur)
except Exception:
    pass


# ---------------------------------------------------------------- apparence (style sobre, clair, très aéré)
COULEURS = {"texte": "#1d1d1f", "discret": "#6e6e73", "trait": "#d2d2d7", "reel": "#c4c4c9", "prevision": "#4a90e2", "marge": "#ffd6a3",
            "alerte": "#ff3b30", "point": "#86868b", "vert": "#8fd19e", "accent": "#0071e3"}
TONS = {"info": ("#f2f7ff", "#0a4a94"), "succes": ("#f0faf3", "#1b6b34"), "alerte": ("#fff8ec", "#8a5a00"), "danger": ("#fff3f2", "#a3261d"),
        "neutre": ("#f5f5f7", "#1d1d1f")}
CSS = """
<style>
html, body, .stApp { background: #fbfbfd !important; color: #1d1d1f; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
  "Segoe UI Variable Display", "Segoe UI", "Helvetica Neue", Arial, sans-serif; -webkit-font-smoothing: antialiased; }
header[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stToolbar"],
  [data-testid="stDecoration"], #MainMenu, footer { display: none !important; }
.block-container { max-width: 1040px; padding: 3.2rem 1.5rem 6rem; }
h1 { font-weight: 600 !important; font-size: 2.8rem !important; letter-spacing: -0.03em; color: #1d1d1f !important; padding: 0.6rem 0 0.4rem; }
h2, h3 { font-weight: 600 !important; letter-spacing: -0.02em; color: #1d1d1f !important; }
.stApp p, .stApp li, .stApp label, .stApp span, [data-testid="stMarkdownContainer"] { color: #1d1d1f; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: #6e6e73 !important; font-size: 0.86rem; }
[data-testid="stMarkdownContainer"] p { font-size: 1.05rem; line-height: 1.55; font-weight: 400; }
[data-testid="stWidgetLabel"] p { color: #6e6e73 !important; font-size: 0.9rem; font-weight: 500; }
/* navigation et choix : boutons en pastille, sans cercle */
[data-testid="stRadioGroup"] { gap: 0.4rem; flex-wrap: wrap; }
[data-testid="stRadioGroup"] > div { margin: 0; }
[data-testid="stRadioOption"] { background: #f0f0f3; border-radius: 980px; padding: 0.4rem 1.1rem; margin: 0; transition: background .2s; cursor: pointer; }
[data-testid="stRadioOption"] > div > div:first-child { display: none !important; }
[data-testid="stRadioOption"] p { font-size: 0.95rem; color: #1d1d1f !important; }
[data-testid="stRadioOption"]:hover { background: #e6e6ea; }
[data-testid="stRadioOption"][data-selected="true"] { background: #1d1d1f; }
[data-testid="stRadioOption"][data-selected="true"] p { color: #ffffff !important; }
/* boutons */
.stButton > button { background: #f0f0f3; color: #1d1d1f; border: none; border-radius: 980px; padding: 0.45rem 1.2rem; font-weight: 500; box-shadow: none; }
.stButton > button:hover { background: #e4e4e8; color: #1d1d1f; border: none; }
.stButton > button p { color: #1d1d1f !important; }
/* listes déroulantes */
div[data-baseweb="select"] > div { background: #ffffff !important; border: 1px solid #d2d2d7 !important; border-radius: 12px !important; color: #1d1d1f !important; }
div[data-baseweb="select"] * { color: #1d1d1f !important; }
div[data-baseweb="popover"], div[data-baseweb="popover"] ul, div[data-baseweb="menu"] { background: #ffffff !important; color: #1d1d1f !important; }
div[data-baseweb="popover"] li { background: #ffffff !important; color: #1d1d1f !important; }
div[data-baseweb="popover"] li:hover { background: #f5f5f7 !important; }
span[data-baseweb="tag"] { background: #e8f1fd !important; border-radius: 980px !important; }
span[data-baseweb="tag"] * { color: #0071e3 !important; }
/* curseur */
div[data-baseweb="slider"] div[role="slider"] { background: #ffffff !important; box-shadow: 0 1px 6px rgba(0,0,0,.25) !important; border: none !important; }
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] { color: #6e6e73 !important; }
/* volet repliable */
[data-testid="stExpander"] { border: 1px solid #e8e8ed; border-radius: 16px; background: #ffffff; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: #1d1d1f !important; }
[data-testid="stExpander"] details { background: #ffffff; border-radius: 16px; }
/* cartes et notes */
.carte { background: #ffffff; border: 1px solid #ececf0; border-radius: 22px; padding: 1.6rem 1.5rem; box-shadow: 0 2px 14px rgba(0,0,0,0.035); height: 100%; }
.carte .titre { color: #6e6e73; font-size: 0.85rem; font-weight: 500; margin-bottom: 0.5rem; }
.carte .valeur { color: #1d1d1f; font-size: 2.6rem; font-weight: 600; letter-spacing: -0.03em; line-height: 1.1; }
.carte .legende { color: #86868b; font-size: 0.85rem; margin-top: 0.55rem; line-height: 1.4; }
.note { border-radius: 18px; padding: 1rem 1.3rem; margin: 0.6rem 0; font-size: 1rem; line-height: 1.5; }
.table-douce { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
.table-douce th { color: #6e6e73; font-weight: 500; text-align: left; padding: 0.7rem 0.6rem; border-bottom: 1px solid #e8e8ed; }
.table-douce td { color: #1d1d1f; padding: 0.7rem 0.6rem; border-bottom: 1px solid #f0f0f3; }
.espace { height: 1.2rem; }
[data-baseweb="tooltip"] > div, [data-baseweb="tooltip"] div { background: #1d1d1f !important; color: #ffffff !important; border-radius: 10px !important; }
</style>
"""


def appliquer_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def palette() -> dict:
    return COULEURS


@contextmanager
def style_graphique():
    """Graphiques épurés : fond transparent, traits fins, couleurs pastel."""
    c = palette()
    with plt.rc_context({"font.size": 13, "axes.labelsize": 12, "axes.titlesize": 14, "legend.fontsize": 11, "text.color": c["texte"],
                         "axes.labelcolor": c["discret"], "xtick.color": c["discret"], "ytick.color": c["discret"], "axes.edgecolor": c["trait"],
                         "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#efeff2", "grid.linewidth": 1.0, "axes.axisbelow": True,
                         "figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True, "font.family": "sans-serif",
                         "font.sans-serif": ["SF Pro Display", "Segoe UI Variable Display", "Segoe UI", "Helvetica Neue", "DejaVu Sans"]}):
        yield c


def note(texte: str, ton: str = "info") -> None:
    fond, encre = TONS[ton]
    st.markdown(f'<div class="note" style="background:{fond};color:{encre}">{texte}</div>', unsafe_allow_html=True)


def carte(titre: str, valeur: str, legende: str = "", aide: str = "") -> str:
    """Carte de chiffre clé (HTML). `aide` apparaît au survol."""
    return (f'<div class="carte" title="{aide}"><div class="titre">{titre}</div><div class="valeur">{valeur}</div>'
            f'<div class="legende">{legende}</div></div>')


def tableau_html(df: pd.DataFrame) -> None:
    df = df.copy()
    df.index.name = None
    df.columns.name = None
    st.markdown(df.to_html(classes="table-douce", border=0, escape=True), unsafe_allow_html=True)


def bandeaux(voit: str, retenir: str) -> None:
    note(f"<b>Ce que vous voyez.</b> {voit}", "info")
    note(f"<b>À retenir.</b> {retenir}", "succes")


# ---------------------------------------------------------------- utilitaires
def fr(value: float, digits: int = 2) -> str:
    """Nombre au format français (virgule décimale)."""
    return "n/d" if value is None or pd.isna(value) else f"{value:.{digits}f}".replace(".", ",")


def manquant(chemin: Path, quoi: str) -> None:
    note(f"Fichier introuvable : {quoi} ({chemin.relative_to(ROOT).as_posix()}). Cette partie ne peut pas être affichée.", "alerte")


@st.cache_data
def lire_csv(chemin: str) -> pd.DataFrame | None:
    path = Path(chemin)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def ligne(df: pd.DataFrame | None, **criteres) -> pd.Series | None:
    if df is None:
        return None
    masque = pd.Series(True, index=df.index)
    for colonne, valeur in criteres.items():
        masque &= df[colonne] == valeur
    return df[masque].iloc[0] if masque.any() else None


@st.cache_data
def scores_officiels() -> pd.DataFrame | None:
    """Scores officiels v1 / v2 : les trois modèles de results/defence, plus le modèle soumis (power_law + KIT) s'il est présent."""
    base, kit = lire_csv(str(DEFENCE / "official_scores.csv")), lire_csv(str(KIT / "official_scores_kit_A.csv"))
    if base is None or kit is None or not AVEC_KIT:
        return base
    return pd.concat([base, kit], ignore_index=True)


@st.cache_data
def resume_kit() -> pd.Series | None:
    """Ligne du modèle soumis (A) et de la base sans KIT dans l'étude pré-enregistrée (CV 15 plis, LODO 3 familles)."""
    resume = lire_csv(str(KIT / "summary.csv"))
    return None if resume is None else resume.set_index("config")


@st.cache_data
def marges_securite() -> list[float]:
    """Marge (points de santé) par classe de distance : q80 de la surestimation en validation croisée."""
    q = lire_csv(str(BIAS / "bias_margin_quantiles.csv"))
    if q is None or "q80" not in q:
        return MARGES_DEFAUT
    valeurs = []
    for classe, defaut in zip(CLASSES_HORIZON, MARGES_DEFAUT):
        r = ligne(q, set="CV", horizon_bucket=classe)
        valeurs.append(float(r.q80) if r is not None else defaut)
    return valeurs


def marge_pour(distance: np.ndarray) -> np.ndarray:
    """Marge de sécurité pour chaque distance (cycles d'usage entre le moment présent et la date prévue)."""
    return np.asarray(marges_securite())[np.searchsorted(BORNES_HORIZON, distance, side="left")]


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
def batteries_validation(jeu: str) -> pd.DataFrame | None:
    path = VALID / jeu / "test.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path).sort_values(["cell_id", "point_index"]).reset_index(drop=True)


def nom_famille(domain_id: str) -> str:
    return domain_id.removeprefix("domain_")[:4]


def trouver_genou(efc: np.ndarray, soh: np.ndarray) -> float | None:
    """EFC où la perte de santé s'accélère nettement (3 fois la vitesse du début de vie, sous 90 %). None si pas de genou net."""
    if len(efc) < 60:
        return None
    pas = max(len(efc) // 40, 5)
    vitesse = (soh[:-pas] - soh[pas:]) / np.maximum(efc[pas:] - efc[:-pas], 1e-6)  # points de santé perdus par cycle d'usage
    reference = np.median(vitesse[: max(int(0.6 * len(vitesse)), 1)])
    candidats = np.flatnonzero((vitesse > 3 * max(reference, 1e-4)) & (soh[:-pas] < 90) & (efc[:-pas] > 0.5 * efc[-1]))
    return float(efc[candidats[0]]) if len(candidats) else None


@st.cache_data
def prevision(jeu: str, cell_id: str, ligne_origine: int) -> dict:
    """Prévision du modèle soumis pour une batterie, avec l'historique jusqu'à la ligne d'origine seulement."""
    module = charger_modele_soumis()
    df = batteries_validation(jeu)
    batterie = df[df.cell_id == cell_id].reset_index(drop=True)
    historique = batterie.iloc[: ligne_origine + 1].drop(columns=["soh_pct"])
    futur = batterie.iloc[ligne_origine + 1:]
    modele = module.load_model()
    cibles = futur.EFC.to_numpy(float)
    predit = module.predict(modele, historique, cibles) if len(cibles) else np.array([])
    cache = modele.cache
    log_b, c = module.posterior(modele, cache)
    e, s = cache.checkups()
    # Part de l'a priori : précision de l'a priori / (précision de l'a priori + précision apportée par les contrôles).
    descripteur = cache.descriptor()
    _, covariance = modele.prior.theta_prior(descripteur)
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
    scores, frugalite = scores_officiels(), lire_csv(str(DEFENCE / "frugality.csv"))
    pl, ref = ligne(scores, model=SOUMIS, split="v2"), ligne(scores, model="mean_rate", split="v2")
    pl_frugal = ligne(frugalite, model="power_law")
    poids_ko = (SUBMISSION.parent / "weights.json").stat().st_size / 1000 if (SUBMISSION.parent / "weights.json").exists() else None
    retenir = "Notre modèle se trompe environ 6 fois moins qu'une prévision simple, sur des batteries qu'il n'a jamais vues."
    if AVEC_KIT:
        retenir += " Des données publiques (KIT, 147 cellules) l'ont rendu plus précis sur les batteries d'un type inconnu."
    if poids_ko is not None:
        retenir += f" Il est léger : {fr(poids_ko, 0)} Ko."
    bandeaux("Les chiffres clés d'un modèle qui prévoit comment la santé d'une batterie baisse avec l'usage.", retenir)
    st.markdown(
        "**Le problème.** Une batterie s'use. Sa santé (en %) part de 100 % et baisse peu à peu.\n\n"
        "**Ce qu'on prédit.** À partir de ce qu'on sait d'une batterie aujourd'hui, on prévoit sa santé plus tard, "
        "quand elle aura fait plus de cycles d'usage (EFC : l'équivalent d'une charge complète).\n\n"
        "**Notre approche.** Une courbe d'usure simple, ajustée sur les mesures de la batterie et guidée par ce qu'on a observé "
        "sur des batteries utilisées de la même façon, y compris des batteries publiques testées par le KIT."
    )
    if scores is None:
        manquant(DEFENCE / "official_scores.csv", "scores officiels")
        return
    colonnes = st.columns(4)
    cartes = []
    if pl is not None:
        cartes.append(("Erreur moyenne", fr(pl.official_mae), "points de santé (%) sur le jeu de test v2",
                       "Écart moyen entre la santé prévue et la santé réelle, en points de pourcentage."))
        if ref is not None:
            cartes.append(("Moins d'erreur que la méthode simple", f"÷ {fr(ref.official_mae / pl.official_mae, 1)}",
                           f"la méthode simple se trompe de {fr(ref.official_mae)} points",
                           "Rapport entre l'erreur de la méthode simple (vitesse d'usure constante) et celle de notre modèle."))
    if pl_frugal is not None:
        cartes.append(("Temps d'entraînement", f"{fr(pl_frugal.train_wall_s, 0)} s", "sur un ordinateur ordinaire, mesuré sans les données publiques",
                       "Temps pour apprendre le modèle sur les batteries d'entraînement."))
    else:
        manquant(DEFENCE / "frugality.csv", "table de sobriété")
    if poids_ko is not None:
        cartes.append(("Taille du modèle", f"{fr(poids_ko, 0)} Ko", "moins qu'une photo", "Place prise par les paramètres appris."))
    for colonne, (titre, valeur, legende, aide) in zip(colonnes, cartes):
        colonne.markdown(carte(titre, valeur, legende, aide), unsafe_allow_html=True)


def pour_les_curieux(res: dict, part: float, niveau: str) -> None:
    with st.expander("Pour les curieux"):
        st.markdown(
            f"- **Courbe d'usure :** santé = 100 − b × EFC^c, avec **b = {fr(res['b'], 4)}** et **c = {fr(res['c'], 3)}**.\n"
            f"- **Contrôles de capacité connus :** {res['n_checkups']}.\n"
            f"- **Part de l'a priori : {niveau} ({fr(100 * part, 0)} %).** L'a priori est ce que l'on sait de batteries utilisées de la même façon. "
            "Il pèse fort quand on a peu de contrôles, moins quand les mesures de la batterie s'accumulent. "
            "Le pourcentage reste élevé car le modèle s'appuie volontairement beaucoup dessus. "
            "Seuils : forte au-dessus de 97 %, moyenne entre 90 et 97 %, faible en dessous."
        )


def fixer(cle: str, valeur: float) -> None:
    st.session_state[cle] = valeur


def page_prevision() -> None:
    st.title("Prévision interactive")
    bandeaux("Une batterie réelle (gris) et la prévision de notre modèle (bleu), faite avec ce que l'on savait au moment choisi.",
             "Plus on prévoit loin, plus la marge d'erreur (orange) grandit : il faut remesurer la batterie régulièrement.")
    if not SUBMISSION.exists():
        manquant(SUBMISSION, "modèle soumis")
        return
    jeu = st.radio("Jeu de test", list(SPLITS), format_func=SPLITS.get, key="jeu", horizontal=True,
                   help="Des batteries mises de côté : le modèle ne les a jamais vues pendant son entraînement.")
    df = batteries_validation(jeu)
    if df is None:
        manquant(VALID / jeu / "test.parquet", "batteries de validation")
        return
    batteries = df.groupby("cell_id").agg(famille=("domain_id", "first"), mesures=("EFC", "size")).reset_index()
    etiquettes = {r.cell_id: f"Batterie {i + 1} · famille {nom_famille(r.famille)} · {r.mesures} mesures" for i, r in batteries.iterrows()}
    cell_id = st.selectbox("Choisir une batterie", list(etiquettes), format_func=etiquettes.get,
                           help="Chaque batterie a sa propre histoire d'usure. La famille est le type de batterie.")
    batterie = df[df.cell_id == cell_id].reset_index(drop=True)
    efc, soh_reel = batterie.EFC.to_numpy(float), batterie.soh_pct.to_numpy(float)
    bas, haut = float(efc[min(20, len(efc) - 2)]), float(efc[-2])
    genou = trouver_genou(efc, soh_reel)
    cle = f"origine_{jeu}_{cell_id}"

    def arrondi(valeur: float) -> float:
        return float(np.clip(bas + round((valeur - bas) / 10.0) * 10.0, bas, haut))

    st.markdown("**Jusqu'où on connaît la batterie ?** Choisissez le moment présent, ou un repère :")
    b1, b2, b3, _ = st.columns([1, 1, 1, 2])
    b1.button("Début de vie", on_click=fixer, args=(cle, arrondi(bas + 0.1 * (haut - bas))), use_container_width=True,
              help="On ne connaît que le tout début de la vie de la batterie : la prévision est la plus difficile.")
    b2.button("Milieu de vie", on_click=fixer, args=(cle, arrondi(bas + 0.5 * (haut - bas))), use_container_width=True,
              help="On connaît la moitié de la durée de vie : la prévision a déjà de quoi s'appuyer.")
    b3.button("Avant le genou", on_click=fixer, args=(cle, arrondi((genou - 300) if genou else bas + 0.8 * (haut - bas))),
              use_container_width=True,
              help="Juste avant l'accélération brutale de l'usure en fin de vie : le cas le plus délicat pour notre courbe.")
    st.session_state.setdefault(cle, arrondi(bas + 0.25 * (haut - bas)))
    origine_efc = st.slider("Cycles d'usage connus (EFC)", bas, haut, step=10.0,
                            key=cle, help="Tout ce qui est avant ce point est connu du modèle. Ce qui est après est prévu, puis comparé à la réalité.")
    ligne_origine = int(np.clip(np.searchsorted(efc, origine_efc, side="right") - 1, 0, len(efc) - 2))
    try:
        res = prevision(jeu, cell_id, ligne_origine)
    except Exception as erreur:
        note(f"Impossible de calculer la prévision : {type(erreur).__name__}: {erreur}", "danger")
        return

    futur = res["efc_futur"]
    distance = futur - efc[ligne_origine]
    marge = marge_pour(distance) if len(futur) else np.array([])
    with style_graphique() as c:
        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.plot(efc, soh_reel, color=c["reel"], lw=2.5, label="Santé réelle (cachée au modèle après le présent)")
        if len(futur):
            ax.fill_between(futur, res["soh_predit"] - marge, res["soh_predit"], color=c["marge"], alpha=0.9, lw=0,
                            label="Marge de sécurité (8 fois sur 10, la réalité est dans la zone ou au-dessus)")
            ax.plot(futur, res["soh_predit"], color=c["prevision"], lw=3, label="Prévision du modèle")
            if distance.max() > SEUIL_LOINTAIN:
                ax.axvspan(efc[ligne_origine] + SEUIL_LOINTAIN, futur.max(), color=c["alerte"], alpha=0.05, lw=0)
        if res["n_checkups"]:
            ax.scatter(res["checkups_e"], res["checkups_s"], color=c["point"], s=26, zorder=3, label="Contrôles de capacité connus")
        ax.scatter([res["ancre"][0]], [res["ancre"][1]], color=c["marge"], edgecolor="white", linewidth=1.5, s=120, marker="D", zorder=4,
                   label="Dernier contrôle (point de départ de la prévision)")
        ax.axvline(efc[ligne_origine], color=c["discret"], ls=":", lw=1.2)
        ax.annotate("Moment présent", (efc[ligne_origine], ax.get_ylim()[0]), xytext=(4, 8), textcoords="offset points", fontsize=11)
        ax.set_xlabel("Cycles d'usage (EFC)")
        ax.set_ylabel("Santé de la batterie (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
        st.pyplot(fig, clear_figure=True)
    st.caption("À gauche du trait pointillé : ce que le modèle connaît. À droite : la prévision (bleu) à comparer à la réalité (gris). "
               "Une zone rosée signale les prévisions à plus de 1 000 cycles d'usage du moment présent.")

    if len(futur) and distance.max() > SEUIL_LOINTAIN:
        note("<b>Prévision lointaine : remesurer conseillé.</b> Au-delà de 1 000 cycles d'usage, l'erreur et le risque de surestimer la santé augmentent nettement.", "alerte")
    if genou is not None and genou > efc[ligne_origine]:
        note("<b>Le genou de fin de vie.</b> Après l'origine, la vraie courbe (gris) plonge brusquement : c'est le « genou », une accélération soudaine de l'usure "
                "en fin de vie. Notre courbe est volontairement régulière et ne le modélise pas : elle ne peut pas l'anticiper. "
                "C'est pourquoi la prévision reste au-dessus de la réalité à ce moment, et pourquoi il faut remesurer.", "neutre")

    part = res["part_prior"]
    niveau = "forte" if part > 0.97 else "moyenne" if part > 0.90 else "faible"
    erreur_future = float(np.mean(np.abs(res["soh_predit"] - soh_reel[ligne_origine + 1:]))) if len(futur) else float("nan")
    st.markdown(f"**Sur cette prévision, l'erreur moyenne est de {fr(erreur_future)} points de santé (%).**")
    pour_les_curieux(res, part, niveau)


def parser_cv() -> dict | None:
    """Ligne power_law du rapport de validation croisée (v1, v2, CV, LODO) et dispersion entre plis."""
    path = CV_DIR / "report.txt"
    if not path.exists():
        return None
    for texte in path.read_text(encoding="utf-8").splitlines():
        if texte.startswith("power_law "):
            valeurs = [float(v) for v in re.findall(r"-?\d+\.\d+", texte)]
            if len(valeurs) >= 10:
                resultat = {"cv": valeurs[2], "lodo": valeurs[9], "lodo_familles": valeurs[6:9]}
                plis = [json.loads(p.read_text(encoding="utf-8")).get("mae") for p in sorted((CV_DIR / "results").glob("power_law__cv_s*_f*.json"))]
                plis = [p for p in plis if p is not None]
                resultat["ecart_plis"] = float(np.std(plis, ddof=1)) if len(plis) > 1 else None
                return resultat
    return None


def page_scores() -> None:
    st.title("Scores")
    bandeaux(f"L'erreur moyenne de {'quatre' if AVEC_KIT else 'trois'} méthodes sur des batteries qu'elles n'ont jamais vues (plus bas = mieux).",
             "Notre modèle fait environ 6 fois moins d'erreur que la méthode simple, sur les deux jeux de test.")
    scores = scores_officiels()
    if scores is None:
        manquant(DEFENCE / "official_scores.csv", "scores officiels")
        return
    with style_graphique() as c:
        fig, ax = plt.subplots(figsize=(10, 5))
        modeles = [m for m in MODELES if ligne(scores, model=m) is not None]
        largeur = 0.8 / len(modeles)
        teintes = {"mean_rate": c["reel"], "power_law": "#a9c8ee", "power_law_kit": c["prevision"], "hybrid": c["vert"]}
        for i, modele in enumerate(modeles):
            nom = MODELES[modele]
            hauteurs = [(lambda v: v.official_mae if v is not None else np.nan)(ligne(scores, model=modele, split=s)) for s in SPLITS]
            barres = ax.bar(np.arange(2) + (i - (len(modeles) - 1) / 2) * largeur, hauteurs, largeur, label=nom, color=teintes[modele])
            ax.bar_label(barres, labels=[fr(h) for h in hauteurs], fontsize=12, padding=3)
        ax.set_xticks(range(2), [SPLITS[s] for s in SPLITS])
        ax.set_ylabel("Erreur moyenne (points de santé, %)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
        st.pyplot(fig, clear_figure=True)
    st.markdown(
        "- **Méthode simple :** suppose que la batterie perd sa santé à vitesse constante, sans rien apprendre. Elle sert de repère.\n"
        "- **Loi de puissance seule (v1.1) :** une courbe d'usure ajustée sur les mesures de la batterie, guidée par les batteries Daher.\n"
        "- **Notre modèle + données publiques :** la même courbe, guidée aussi par 147 batteries publiques du KIT. C'est le modèle soumis.\n"
        "- **Modèle hybride :** la loi de puissance seule corrigée par un apprentissage. Meilleur sur v1, un peu moins bon sur v2."
    )
    tableau = scores.pivot(index="model", columns="split", values="official_mae").reindex([m for m in MODELES if m in set(scores.model)])
    tableau.index = [MODELES[m] for m in tableau.index]
    tableau.columns = [f"Erreur sur {SPLITS.get(c, c)} (points de santé)" for c in tableau.columns]
    with st.expander("Voir les chiffres exacts"):
        tableau_html(tableau.map(lambda v: fr(v, 4)))

    st.subheader("Est-ce solide ?")
    resume = resume_kit() if AVEC_KIT else None
    c1, c2 = st.columns(2)
    if resume is not None and {"A", "base"} <= set(resume.index):
        a, base = resume.loc["A"], resume.loc["base"]
        c1.markdown(carte("Test de stabilité", f"{fr(a.cv_mean)} points",
                          f"On cache des batteries au hasard, on apprend sur les autres, puis on teste sur celles cachées. 15 essais, "
                          f"tous meilleurs qu'avant les données publiques ({fr(base.cv_mean)} points).",
                          "Validation croisée : on cache des batteries au hasard, on entraîne sur les autres, on teste sur les cachées."), unsafe_allow_html=True)
        c2.markdown(carte("Test sur un type inconnu", f"{fr(a.lodo_mean)} points",
                          f"On retire une famille entière de batteries et on teste dessus : {fr(base.lodo_mean)} points avant les données publiques. "
                          f"Par famille : b346 {fr(base.lodo_b346, 1)} → {fr(a.lodo_b346, 1)}, d18b {fr(base.lodo_d18b, 1)} → {fr(a.lodo_d18b, 1)}, "
                          f"e304 {fr(base.lodo_e304, 1)} → {fr(a.lodo_e304, 1)}.",
                          "LODO : on retire toute une famille de batteries de l'entraînement, puis on teste dessus."), unsafe_allow_html=True)
        note("<b>Vérification finale.</b> Sur 15 batteries gardées secrètes jusqu'au bout et testées une seule fois, l'erreur passe de 5,26 à "
             "5,07 points avec les données publiques ; 12 batteries sur 15 s'améliorent.", "succes")
        return
    cv = parser_cv()
    if cv is None:
        manquant(CV_DIR / "report.txt", "rapport de validation croisée")
        return
    c1.markdown(carte("Test de stabilité", f"{fr(cv['cv'], 1)} points",
                      "On cache des batteries au hasard, on apprend sur les autres, puis on teste sur celles cachées. 15 essais.",
                      "Validation croisée : on cache des batteries au hasard, on entraîne sur les autres, on teste sur les cachées."), unsafe_allow_html=True)
    c2.markdown(carte("Test sur un type inconnu", f"{fr(cv['lodo'], 1)} points",
                      f"On retire une famille entière de batteries et on teste dessus. Par famille : b346 {fr(cv['lodo_familles'][0], 1)}, "
                      f"d18b {fr(cv['lodo_familles'][1], 1)}, e304 {fr(cv['lodo_familles'][2], 1)}. Sur un type jamais vu, l'erreur est plus forte.",
                      "LODO : on retire toute une famille de batteries de l'entraînement, puis on teste dessus."), unsafe_allow_html=True)


def page_securite() -> None:
    st.title("Sécurité")
    bandeaux("Combien le modèle se trompe dans le sens dangereux (croire la batterie en meilleure santé qu'elle n'est), selon la distance de la prévision.",
             "Au-delà de ~1 000 cycles d'usage (EFC), remesurer la batterie.")
    bias = lire_csv(str(BIAS / "bias_breakdown.csv"))
    if bias is None:
        manquant(BIAS / "bias_breakdown.csv", "étude de la surestimation")
        return
    st.markdown("Une **surestimation** (erreur positive) veut dire que le modèle croit la batterie en meilleure santé qu'elle ne l'est : c'est l'erreur la plus risquée.")
    if AVEC_KIT:
        note("<b>Avec les données publiques (modèle soumis).</b> Les surestimations de plus de 5 points passent de 15,1 à 12,6 % en test de stabilité "
             "et de 10,3 à 9,1 % sur les 15 batteries de la vérification finale. Les graphiques détaillés ci-dessous portent sur la loi de puissance seule (v1.1).", "info")
    jeux = {"CV": "Test de stabilité (batteries cachées)", "v1": "Jeu de test v1", "v2": "Jeu de test v2"}
    jeu = st.radio("Sur quelles batteries ?", list(jeux), format_func=jeux.get, horizontal=True,
                   help="Les batteries sur lesquelles l'erreur est mesurée. Toutes étaient cachées au modèle.")
    choix = st.multiselect("Modèles à comparer", ["power_law", "hybrid"], default=["power_law"], format_func=lambda m: MODELES[m],
                           help="Vous pouvez comparer notre modèle et le modèle hybride.")
    horizon = bias[(bias.dimension == "horizon") & (bias.set == jeu) & (bias.model.isin(choix))]
    if horizon.empty:
        note("Aucune donnée pour cette sélection.", "neutre")
        return
    groupes = list(dict.fromkeys(horizon.group))
    with style_graphique() as c:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        largeur = 0.8 / max(len(choix), 1)
        couleurs = [c["prevision"], c["vert"]]
        for i, modele in enumerate(choix):
            d = horizon[horizon.model == modele].set_index("group").reindex(groupes)
            positions = np.arange(len(groupes)) + (i - (len(choix) - 1) / 2) * largeur
            ax1.bar(positions, d.mean_signed, largeur, label=MODELES[modele], color=couleurs[i])
            ax2.bar(positions, d.over_gt5_pct, largeur, label=MODELES[modele], color=couleurs[i])
        for ax, titre, unite in ((ax1, "Erreur moyenne vers le haut", "points de santé (> 0 : surestimation)"),
                                 (ax2, "Surestimations de plus de 5 points", "% des prévisions")):
            ax.set_xticks(range(len(groupes)), [g.replace("-", "\n à ") if g[0].isdigit() else g.replace(">", "plus de\n") for g in groupes])
            ax.set_xlabel("Distance de la prévision (cycles d'usage, EFC)")
            ax.set_ylabel(unite)
            ax.set_title(titre)
            ax.spines[["top", "right"]].set_visible(False)
        ax1.axhline(0, color=c["trait"], lw=1)
        ax1.legend(frameon=False)
        st.pyplot(fig, clear_figure=True)
    note("<b>Au-delà de ~1000 EFC, remesurer.</b> Plus on prévoit loin du moment présent, plus l'erreur et le risque de surestimation augmentent. "
             "Un nouveau contrôle de capacité remet la prévision sur de bons rails.", "danger")
    st.caption("La distance se compte depuis le moment présent, c'est-à-dire le dernier point connu de la batterie. "
               "Au-delà de 1 500 cycles d'usage, plus de 30 % des prévisions surestiment de plus de 5 points (batteries cachées).")


def page_sobriete() -> None:
    st.title("Sobriété")
    frugalite = lire_csv(str(DEFENCE / "frugality.csv"))
    pl = ligne(frugalite, model="power_law")
    retenir = "Notre modèle est léger et rapide à apprendre."
    if pl is not None:
        retenir = (f"La loi de puissance seule tient en {fr(pl.weights_kb, 0)} Ko, s'apprend en {fr(pl.train_wall_s, 0)} s et consomme au plus "
                   f"{fr(pl.train_wh_upper, 2)} Wh pour s'entraîner.")
    if AVEC_KIT and (SUBMISSION.parent / "weights.json").exists():
        retenir += (f" Le modèle soumis, avec les données publiques, pèse {fr((SUBMISSION.parent / 'weights.json').stat().st_size / 1000, 0)} Ko "
                    "pour le même temps de prévision, toujours 3 fichiers et NumPy seul.")
    bandeaux("Ce que coûte chaque modèle : place mémoire, temps de calcul et énergie (mesures faites sans les données publiques).", retenir)
    if frugalite is None:
        manquant(DEFENCE / "frugality.csv", "table de sobriété")
        return
    colonnes = {
        "model": "Modèle", "weights_kb": "Taille du modèle (Ko)", "code_kb": "Taille du code (Ko)", "train_wall_s": "Temps d'apprentissage (s)",
        "train_wh_upper": "Énergie d'apprentissage (Wh, au plus)", "train_peak_ram_mb": "Mémoire max à l'apprentissage (Mo)",
        "predict_v1_s": "Prévisions du jeu v1 (s)", "predict_v2_s": "Prévisions du jeu v2 (s)",
        "predict_v1_mwh_per_1000_forecasts_upper": "Énergie pour 1000 prévisions (mWh, au plus)",
    }
    manquantes = [col for col in colonnes if col not in frugalite]
    if manquantes:
        note(f"Colonnes absentes de frugality.csv : {', '.join(manquantes)}.", "alerte")
        return
    tableau = frugalite[list(colonnes)].rename(columns=colonnes)
    tableau["Modèle"] = tableau["Modèle"].map(lambda m: MODELES.get(m, m))
    tableau_html(tableau.set_index("Modèle").T.map(lambda v: fr(v, 3) if isinstance(v, float) else v))
    st.caption("Les énergies sont des maxima estimés à partir du temps de calcul et de la puissance du processeur, pas des mesures sur prise. "
               "Le modèle hybride est plus précis sur v1 mais pèse 14 fois plus lourd et s'apprend près de 4 fois plus longtemps.")


PAGES = {"Accueil": page_accueil, "Prévision interactive": page_prevision, "Scores": page_scores,
         "Sécurité": page_securite, "Sobriété": page_sobriete}
appliquer_style()
page = st.radio("Navigation", list(PAGES), horizontal=True, label_visibility="collapsed", key="page")
PAGES[page]()
