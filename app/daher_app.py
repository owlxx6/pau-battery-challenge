"""Application de démonstration Daher : prévoir la santé d'une batterie avec le modèle power_law, pour un public non expert.

Lancer depuis la racine du dépôt : streamlit run app/daher_app.py

Lecture seule : le modèle soumis (submissions_final/power_law), les résultats (results/defence, results/overestimation,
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
SUBMISSION = ROOT / "submissions_final" / "power_law" / "submission.py"
DEFENCE = ROOT / "results" / "defence"
BIAS = ROOT / "results" / "overestimation"
CV_DIR = ROOT / "results" / "forecast" / "cv"
VALID = ROOT / "data" / "valid"

MODELES = {"mean_rate": "Méthode simple (référence)", "power_law": "Notre modèle (loi de puissance)", "hybrid": "Modèle hybride"}
SPLITS = {"v1": "Jeu de test v1 (26 batteries)", "v2": "Jeu de test v2 (16 batteries)"}
# Marge de sécurité : 80e centile de la surestimation (prévision - réel), en points de santé, par distance de prévision (validation croisée,
# batteries cachées pendant l'entraînement). Valeurs de results/overestimation/bias_margin_quantiles.csv, utilisées si le fichier manque.
CLASSES_HORIZON = ["0-50", "50-150", "150-300", "300-700", "700-1500", ">1500"]
BORNES_HORIZON = [50, 150, 300, 700, 1500]
MARGES_DEFAUT = [0.7, 1.2, 1.8, 2.3, 3.8, 8.5]
SEUIL_LOINTAIN = 1000  # cycles d'usage au-delà desquels on conseille de remesurer

st.set_page_config(page_title="Santé de batterie : prévision", page_icon="🔋", layout="wide")


# ---------------------------------------------------------------- apparence
def theme_sombre() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def palette() -> dict:
    if theme_sombre():
        return {"texte": "#e8e8e8", "reel": "#a0a4aa", "prevision": "#4da3ff", "marge": "#ffb347", "alerte": "#ff6b6b", "point": "#ffffff", "vert": "#5ccf7a"}
    return {"texte": "#262730", "reel": "#8a8f98", "prevision": "#1f77b4", "marge": "#ffb347", "alerte": "#d62728", "point": "#262730", "vert": "#2ca02c"}


@contextmanager
def style_graphique():
    """Graphiques lisibles : grande police, fond transparent, couleurs adaptées au thème de la page."""
    c = palette()
    with plt.rc_context({"font.size": 13, "axes.labelsize": 13, "axes.titlesize": 14, "legend.fontsize": 11, "text.color": c["texte"],
                         "axes.labelcolor": c["texte"], "xtick.color": c["texte"], "ytick.color": c["texte"], "axes.edgecolor": c["texte"],
                         "figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True}):
        yield c


def bandeaux(voit: str, retenir: str) -> None:
    st.info(f"**Ce que vous voyez :** {voit}", icon="👀")
    st.success(f"**À retenir :** {retenir}", icon="💡")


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


def ligne(df: pd.DataFrame | None, **criteres) -> pd.Series | None:
    if df is None:
        return None
    masque = pd.Series(True, index=df.index)
    for colonne, valeur in criteres.items():
        masque &= df[colonne] == valeur
    return df[masque].iloc[0] if masque.any() else None


@st.cache_data
def scores_officiels() -> pd.DataFrame | None:
    return lire_csv(str(DEFENCE / "official_scores.csv"))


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
    st.title("🔋 Prévoir la santé d'une batterie")
    scores, frugalite = scores_officiels(), lire_csv(str(DEFENCE / "frugality.csv"))
    pl, ref = ligne(scores, model="power_law", split="v2"), ligne(scores, model="mean_rate", split="v2")
    pl_frugal = ligne(frugalite, model="power_law")
    retenir = "Notre modèle se trompe environ 6 fois moins qu'une prévision simple, sur des batteries qu'il n'a jamais vues."
    if pl_frugal is not None:
        retenir += f" Il est léger : {fr(pl_frugal.weights_kb, 0)} Ko et {fr(pl_frugal.train_wall_s, 0)} s d'entraînement."
    bandeaux("Les chiffres clés d'un modèle qui prévoit comment la santé d'une batterie baisse avec l'usage.", retenir)
    st.markdown(
        "**Le problème.** Une batterie s'use. Sa santé (en %) part de 100 % et baisse peu à peu.\n\n"
        "**Ce qu'on prédit.** À partir de ce qu'on sait d'une batterie aujourd'hui, on prévoit sa santé plus tard, "
        "quand elle aura fait plus de cycles d'usage (EFC : l'équivalent d'une charge complète).\n\n"
        "**Notre approche.** Une courbe d'usure simple, ajustée sur les mesures de la batterie et guidée par ce qu'on a observé "
        "sur des batteries utilisées de la même façon."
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
        cartes.append(("Temps d'entraînement", f"{fr(pl_frugal.train_wall_s, 0)} s", "sur un ordinateur ordinaire", "Temps pour apprendre le modèle sur les batteries d'entraînement."))
        cartes.append(("Taille du modèle", f"{fr(pl_frugal.weights_kb, 0)} Ko", "moins qu'une photo", "Place prise par les paramètres appris."))
    else:
        manquant(DEFENCE / "frugality.csv", "table de sobriété")
    for colonne, (titre, valeur, legende, aide) in zip(colonnes, cartes):
        with colonne.container(border=True):
            st.metric(titre, valeur, help=aide)
            st.caption(legende)


def pour_les_curieux(res: dict, part: float, niveau: str) -> None:
    with st.expander("🔬 Pour les curieux"):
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
    st.title("📈 Prévision interactive")
    bandeaux("Une batterie réelle (gris) et la prévision de notre modèle (bleu), faite avec ce que l'on savait au moment choisi.",
             "Plus on prévoit loin, plus la marge d'erreur (orange) grandit : il faut remesurer la batterie régulièrement.")
    if not SUBMISSION.exists():
        manquant(SUBMISSION, "modèle soumis")
        return
    jeu = st.sidebar.radio("Jeu de test", list(SPLITS), format_func=SPLITS.get, key="jeu",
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
    b1.button("🌱 Début de vie", on_click=fixer, args=(cle, arrondi(bas + 0.1 * (haut - bas))), use_container_width=True,
              help="On ne connaît que le tout début de la vie de la batterie : la prévision est la plus difficile.")
    b2.button("⚖️ Milieu de vie", on_click=fixer, args=(cle, arrondi(bas + 0.5 * (haut - bas))), use_container_width=True,
              help="On connaît la moitié de la durée de vie : la prévision a déjà de quoi s'appuyer.")
    b3.button("⚠️ Avant le genou", on_click=fixer, args=(cle, arrondi((genou - 300) if genou else bas + 0.8 * (haut - bas))),
              use_container_width=True,
              help="Juste avant l'accélération brutale de l'usure en fin de vie : le cas le plus délicat pour notre courbe.")
    st.session_state.setdefault(cle, arrondi(bas + 0.25 * (haut - bas)))
    origine_efc = st.slider("Cycles d'usage connus (EFC)", bas, haut, step=10.0,
                            key=cle, help="Tout ce qui est avant ce point est connu du modèle. Ce qui est après est prévu, puis comparé à la réalité.")
    ligne_origine = int(np.clip(np.searchsorted(efc, origine_efc, side="right") - 1, 0, len(efc) - 2))
    try:
        res = prevision(jeu, cell_id, ligne_origine)
    except Exception as erreur:
        st.error(f"Impossible de calculer la prévision : {type(erreur).__name__}: {erreur}")
        return

    futur = res["efc_futur"]
    distance = futur - efc[ligne_origine]
    marge = marge_pour(distance) if len(futur) else np.array([])
    with style_graphique() as c:
        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.plot(efc, soh_reel, color=c["reel"], lw=2.5, label="Santé réelle (cachée au modèle après le présent)")
        if len(futur):
            ax.fill_between(futur, res["soh_predit"] - marge, res["soh_predit"], color=c["marge"], alpha=0.35, lw=0,
                            label="Marge de sécurité (8 fois sur 10, la réalité est dans la zone ou au-dessus)")
            ax.plot(futur, res["soh_predit"], color=c["prevision"], lw=3, label="Prévision du modèle")
            if distance.max() > SEUIL_LOINTAIN:
                ax.axvspan(efc[ligne_origine] + SEUIL_LOINTAIN, futur.max(), color=c["alerte"], alpha=0.07, lw=0)
        if res["n_checkups"]:
            ax.scatter(res["checkups_e"], res["checkups_s"], color=c["point"], s=26, zorder=3, label="Contrôles de capacité connus")
        ax.scatter([res["ancre"][0]], [res["ancre"][1]], color=c["marge"], edgecolor=c["texte"], s=130, marker="D", zorder=4,
                   label="Dernier contrôle (point de départ de la prévision)")
        ax.axvline(efc[ligne_origine], color=c["texte"], ls=":", lw=1.3)
        ax.annotate("Moment présent", (efc[ligne_origine], ax.get_ylim()[0]), xytext=(4, 8), textcoords="offset points", fontsize=11)
        ax.set_xlabel("Cycles d'usage (EFC)")
        ax.set_ylabel("Santé de la batterie (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
        st.pyplot(fig, clear_figure=True)
    st.caption("À gauche du trait pointillé : ce que le modèle connaît. À droite : la prévision (bleu) à comparer à la réalité (gris). "
               "Une zone rosée signale les prévisions à plus de 1 000 cycles d'usage du moment présent.")

    if len(futur) and distance.max() > SEUIL_LOINTAIN:
        st.warning("**Prévision lointaine : remesurer conseillé.** Au-delà de 1 000 cycles d'usage, l'erreur et le risque de surestimer la santé augmentent nettement.")
    if genou is not None and genou > efc[ligne_origine]:
        st.info("**Le genou de fin de vie.** Après l'origine, la vraie courbe (gris) plonge brusquement : c'est le « genou », une accélération soudaine de l'usure "
                "en fin de vie. Notre courbe est volontairement régulière et ne le modélise pas : elle ne peut pas l'anticiper. "
                "C'est pourquoi la prévision reste au-dessus de la réalité à ce moment, et pourquoi il faut remesurer.", icon="📉")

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
    st.title("🏆 Scores")
    bandeaux("L'erreur moyenne de trois méthodes sur des batteries qu'elles n'ont jamais vues (plus bas = mieux).",
             "Notre modèle fait environ 6 fois moins d'erreur que la méthode simple, sur les deux jeux de test.")
    scores = scores_officiels()
    if scores is None:
        manquant(DEFENCE / "official_scores.csv", "scores officiels")
        return
    with style_graphique() as c:
        fig, ax = plt.subplots(figsize=(10, 5))
        largeur = 0.26
        for i, (modele, nom) in enumerate(MODELES.items()):
            hauteurs = [(lambda v: v.official_mae if v is not None else np.nan)(ligne(scores, model=modele, split=s)) for s in SPLITS]
            barres = ax.bar(np.arange(2) + (i - 1) * largeur, hauteurs, largeur, label=nom, color=[c["reel"], c["prevision"], c["vert"]][i])
            ax.bar_label(barres, labels=[fr(h) for h in hauteurs], fontsize=12, padding=3)
        ax.set_xticks(range(2), [SPLITS[s] for s in SPLITS])
        ax.set_ylabel("Erreur moyenne (points de santé, %)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
        st.pyplot(fig, clear_figure=True)
    st.markdown(
        "- **Méthode simple :** suppose que la batterie perd sa santé à vitesse constante, sans rien apprendre. Elle sert de repère.\n"
        "- **Notre modèle :** une courbe d'usure ajustée sur les mesures de la batterie. C'est le modèle soumis.\n"
        "- **Modèle hybride :** notre modèle corrigé par un apprentissage. Meilleur sur v1, un peu moins bon sur v2."
    )
    tableau = scores.pivot(index="model", columns="split", values="official_mae").reindex(list(MODELES))
    tableau.index = [MODELES[m] for m in tableau.index]
    tableau.columns = [f"Erreur sur {SPLITS.get(c, c)} (points de santé)" for c in tableau.columns]
    with st.expander("Voir les chiffres exacts"):
        st.dataframe(tableau.map(lambda v: fr(v, 4)), use_container_width=True)

    st.subheader("Est-ce solide ?")
    cv = parser_cv()
    if cv is None:
        manquant(CV_DIR / "report.txt", "rapport de validation croisée")
        return
    c1, c2 = st.columns(2)
    ecart = f" Écart-type entre les essais : {fr(cv['ecart_plis'], 1)}." if cv["ecart_plis"] is not None else ""
    with c1.container(border=True):
        st.metric("Test de stabilité", f"{fr(cv['cv'], 1)} points", help="Validation croisée : on cache des batteries au hasard, on entraîne sur les autres, on teste sur les cachées.")
        st.caption(f"On cache des batteries au hasard, on apprend sur les autres, puis on teste sur celles cachées. 15 essais.{ecart}")
    with c2.container(border=True):
        st.metric("Test sur un type inconnu", f"{fr(cv['lodo'], 1)} points", help="LODO : on retire toute une famille de batteries de l'entraînement, puis on teste dessus.")
        st.caption(f"On retire une famille entière de batteries et on teste dessus. Par famille : b346 {fr(cv['lodo_familles'][0], 1)}, "
                   f"d18b {fr(cv['lodo_familles'][1], 1)}, e304 {fr(cv['lodo_familles'][2], 1)}. Sur un type jamais vu, l'erreur est plus forte.")


def page_securite() -> None:
    st.title("🛡️ Sécurité")
    bandeaux("Combien le modèle se trompe dans le sens dangereux (croire la batterie en meilleure santé qu'elle n'est), selon la distance de la prévision.",
             "Au-delà de ~1 000 cycles d'usage (EFC), remesurer la batterie.")
    bias = lire_csv(str(BIAS / "bias_breakdown.csv"))
    if bias is None:
        manquant(BIAS / "bias_breakdown.csv", "étude de la surestimation")
        return
    st.markdown("Une **surestimation** (erreur positive) veut dire que le modèle croit la batterie en meilleure santé qu'elle ne l'est : c'est l'erreur la plus risquée.")
    jeux = {"CV": "Test de stabilité (batteries cachées)", "v1": "Jeu de test v1", "v2": "Jeu de test v2"}
    jeu = st.radio("Sur quelles batteries ?", list(jeux), format_func=jeux.get, horizontal=True,
                   help="Les batteries sur lesquelles l'erreur est mesurée. Toutes étaient cachées au modèle.")
    choix = st.multiselect("Modèles à comparer", ["power_law", "hybrid"], default=["power_law"], format_func=lambda m: MODELES[m],
                           help="Vous pouvez comparer notre modèle et le modèle hybride.")
    horizon = bias[(bias.dimension == "horizon") & (bias.set == jeu) & (bias.model.isin(choix))]
    if horizon.empty:
        st.info("Aucune donnée pour cette sélection.")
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
        ax1.axhline(0, color=c["texte"], lw=0.8)
        ax1.legend(frameon=False)
        st.pyplot(fig, clear_figure=True)
    st.error("**Au-delà de ~1000 EFC, remesurer.** Plus on prévoit loin du moment présent, plus l'erreur et le risque de surestimation augmentent. "
             "Un nouveau contrôle de capacité remet la prévision sur de bons rails.")
    st.caption("La distance se compte depuis le moment présent, c'est-à-dire le dernier point connu de la batterie. "
               "Au-delà de 1 500 cycles d'usage, plus de 30 % des prévisions surestiment de plus de 5 points (batteries cachées).")


def page_sobriete() -> None:
    st.title("🌱 Sobriété")
    frugalite = lire_csv(str(DEFENCE / "frugality.csv"))
    pl = ligne(frugalite, model="power_law")
    retenir = "Notre modèle est léger et rapide à apprendre."
    if pl is not None:
        retenir = (f"Notre modèle tient en {fr(pl.weights_kb, 0)} Ko, s'apprend en {fr(pl.train_wall_s, 0)} s et consomme au plus "
                   f"{fr(pl.train_wh_upper, 2)} Wh pour s'entraîner.")
    bandeaux("Ce que coûte chaque modèle : place mémoire, temps de calcul et énergie.", retenir)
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
        st.warning(f"Colonnes absentes de frugality.csv : {', '.join(manquantes)}.")
        return
    tableau = frugalite[list(colonnes)].rename(columns=colonnes)
    tableau["Modèle"] = tableau["Modèle"].map(lambda m: MODELES.get(m, m))
    st.dataframe(tableau.set_index("Modèle").map(lambda v: fr(v, 3) if isinstance(v, float) else v), use_container_width=True)
    st.caption("Les énergies sont des maxima estimés à partir du temps de calcul et de la puissance du processeur, pas des mesures sur prise. "
               "Le modèle hybride est plus précis sur v1 mais pèse 14 fois plus lourd et s'apprend près de 4 fois plus longtemps.")


PAGES = {"🏠 Accueil": page_accueil, "📈 Prévision interactive": page_prevision, "🏆 Scores": page_scores,
         "🛡️ Sécurité": page_securite, "🌱 Sobriété": page_sobriete}
page = st.sidebar.radio("Navigation", list(PAGES), help="Choisissez la page à afficher.")
PAGES[page]()
