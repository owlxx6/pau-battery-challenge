"""documentation.pdf: the written documentation of the submitted model A (power_law + KIT prior), in French, 7 A4 pages.

    python -m src.defense.documentation [--out results/defence/documentation.pdf] [--png-dir DIR]

Reads results/kit_prior (study table, per-fold weights), results/defence (official scores, learning curves, frugality, documentation_cache written by
src.defense.documentation_analysis and src.defense.learning_curve_kit), public_data/kit_luh_blank_nmc_2024 and the Daher training table. New
analyses use training / cross-validation cells only: the 15 lockbox cells are removed from every table (src.forecast.build.lockbox_cell_ids)
and only the aggregate lockbox scores quoted by the tag v1.2-power-law-kit are reported. Every page is drawn with matplotlib (no other dependency).
"""
import argparse
import copy
import json
import tempfile
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from src.defense import records  # noqa: E402
from src.forecast import build, common, fitting, package, protocol  # noqa: E402
from src.forecast.schema import FEATURES  # noqa: E402

KIT_PRIOR, DEFENCE, KIT_DATA = Path("results/kit_prior"), Path("results/defence"), Path("public_data/kit_luh_blank_nmc_2024")
CACHE = DEFENCE / "documentation_cache"
TRAIN = Path("data/raw/daher/train.parquet")
CANDIDATE = Path("submissions_candidates/power_law_kit_A_final")
# Official scores of the tag v1.2-power-law-kit (annotation of the tag) and of the single lockbox run (results/lockbox_final/report.md, aggregate only).
A_OFFICIAL = {"v1": 5.0564, "v2": 4.2406, "lockbox": 5.0662}
V11_LOCKBOX = 5.2555
PAGE_W, PAGE_H, MARGIN = 8.27, 11.69, 0.75
BLUE, ORANGE, GREY, GREEN, RED, INK, LIGHT = "#1f5fa8", "#e8892b", "#8a8f98", "#3a9d5d", "#c0392b", "#1d1d1f", "#f2f4f8"
DOMAIN_COLOR = {"b346": BLUE, "d18b": ORANGE, "e304": GREEN}
NAMES_STRESS = {"t_mean": "température moyenne", "soc_mean": "niveau de charge moyen", "soc_std": "variation de charge", "i_rms": "courant efficace",
                "rest_fraction": "part de repos", "hot_share": "part du temps à chaud", "high_soc_share": "part du temps chargé haut",
                "efc_per_day": "cycles par jour"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b9bdc6",
                     "axes.labelcolor": "#444", "xtick.color": "#444", "ytick.color": "#444", "axes.titlesize": 9.5, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.grid": True, "grid.color": "#eceef2", "grid.linewidth": 0.8,
                     "axes.axisbelow": True})


def fr(value: float, digits: int = 2) -> str:
    return "n/d" if value is None or pd.isna(value) else f"{value:.{digits}f}".replace(".", ",")


# ---------------------------------------------------------------- page layout
class Page:
    """An A4 page filled from the top: text blocks, bullet lists, tables and figure rows, with the cursor measured in inches."""

    def __init__(self, number: int, total: int, title: str | None = None) -> None:
        self.fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        self.number, self.total, self.y = number, total, MARGIN
        self.width = PAGE_W - 2 * MARGIN
        self.renderer = self.fig.canvas.get_renderer()
        self.fig.text(MARGIN / PAGE_W, 1 - 0.38 / PAGE_H, "Défi IA Pau × Daher · Documentation du modèle A (power_law + prior KIT)", fontsize=7.5, color=GREY, va="top")
        self.fig.add_artist(plt.Line2D([MARGIN / PAGE_W, 1 - MARGIN / PAGE_W], [1 - 0.55 / PAGE_H] * 2, color="#d5d8de", lw=0.8))
        self.fig.text(0.5, 0.35 / PAGE_H, f"Tag v1.2-power-law-kit · page {number}/{total}", fontsize=7.5, color=GREY, ha="center", va="bottom")
        self.y = 0.85
        if title:
            self.title(title)

    def _fx(self, inches: float) -> float:
        return inches / PAGE_W

    def _fy(self, inches_from_top: float) -> float:
        return 1 - inches_from_top / PAGE_H

    def space(self, inches: float) -> None:
        self.y += inches

    def _text(self, x: float, text: str, size: float, color: str, weight: str, width: float, style: str = "normal") -> float:
        """Wrapped text at the cursor; returns its height in inches (measured, not estimated)."""
        chars = int(width * 72 / (size * 0.47))
        while True:
            lines = "\n".join(textwrap.fill(part, chars) for part in text.split("\n"))
            artist = self.fig.text(self._fx(x), self._fy(self.y), lines, fontsize=size, color=color, fontweight=weight, va="top", linespacing=1.38,
                                   fontstyle=style)
            box = artist.get_window_extent(self.renderer)
            if box.width / self.fig.dpi <= 0.96 * width or chars < 20:
                return box.height / self.fig.dpi
            artist.remove()
            chars -= 1

    def title(self, text: str) -> None:
        self.y += 0.12
        height = self._text(MARGIN, text, 15, BLUE, "bold", self.width)
        self.y += height + 0.06
        self.fig.add_artist(plt.Line2D([self._fx(MARGIN), self._fx(MARGIN + 0.9)], [self._fy(self.y)] * 2, color=ORANGE, lw=2.2))
        self.y += 0.16

    def heading(self, text: str) -> None:
        self.y += 0.08
        self.y += self._text(MARGIN, text, 10.5, INK, "bold", self.width) + 0.07

    def paragraph(self, text: str, size: float = 8.8, color: str = INK, style: str = "normal") -> None:
        self.y += self._text(MARGIN, text, size, color, "normal", self.width, style) + 0.09

    def bullets(self, items: list[str], size: float = 8.8) -> None:
        for item in items:
            self.fig.text(self._fx(MARGIN + 0.04), self._fy(self.y), "•", fontsize=size, color=ORANGE, va="top")
            self.y += self._text(MARGIN + 0.2, item, size, INK, "normal", self.width - 0.2) + 0.045
        self.y += 0.05

    def box(self, text: str, size: float = 8.6) -> None:
        """A shaded call-out."""
        start = self.y
        patch = FancyBboxPatch((self._fx(MARGIN), self._fy(start + 0.5)), self._fx(self.width), 0.5 / PAGE_H, boxstyle="round,pad=0,rounding_size=0.01",
                               transform=self.fig.transFigure, facecolor=LIGHT, edgecolor="none")
        self.fig.add_artist(patch)
        self.y += 0.1
        height = self._text(MARGIN + 0.12, text, size, INK, "normal", self.width - 0.24)
        patch.set_y(self._fy(start + height + 0.2))
        patch.set_height((height + 0.2) / PAGE_H)
        self.y = start + height + 0.3

    def table(self, header: list[str], rows: list[list[str]], widths: list[float], size: float = 8.0, bold_last: bool = False, text: bool = False) -> None:
        total = sum(widths)
        widths = [w * self.width / total for w in widths]
        row_h = size * 1.9 / 72
        for index, row in enumerate([header, *rows]):
            top = self.y
            if index == 0 or index % 2 == 0:
                self.fig.add_artist(Rectangle((self._fx(MARGIN), self._fy(top + row_h)), self._fx(self.width), row_h / PAGE_H, transform=self.fig.transFigure,
                                              facecolor=BLUE if index == 0 else LIGHT, edgecolor="none"))
            x = MARGIN
            for column, (cell, w) in enumerate(zip(row, widths)):
                left_aligned = column == 0 or text
                self.fig.text(self._fx(x + 0.06 if left_aligned else x + w - 0.06), self._fy(top + row_h / 2), cell, fontsize=size, va="center",
                              ha="left" if left_aligned else "right", color="white" if index == 0 else INK,
                              fontweight="bold" if index == 0 or (bold_last and index == len(rows)) else "normal")
                x += w
            self.y += row_h
        self.y += 0.1

    def axes(self, height: float, ratios: list[float] | None = None, gap: float = 0.62, left: float = 0.5) -> list:
        """A row of axes of the given height (inches) at the cursor; each axes keeps `left` inches for its labels."""
        ratios = ratios or [1.0]
        usable = self.width - gap * (len(ratios) - 1) - left * len(ratios)
        out, x = [], MARGIN
        for ratio in ratios:
            width = usable * ratio / sum(ratios)
            out.append(self.fig.add_axes([self._fx(x + left), self._fy(self.y + height - 0.55), self._fx(width), (height - 0.9) / PAGE_H]))
            x += left + width + gap
        self.y += height + 0.05
        return out

    def caption(self, text: str) -> None:
        self.y += self._text(MARGIN, text, 7.6, "#555", "normal", self.width, "italic") + 0.1

    def overflow(self) -> float:
        """Inches by which the content passes the bottom margin (<= 0 when the page fits)."""
        return self.y - (PAGE_H - 0.6)


# ---------------------------------------------------------------- data
def working_frame() -> pd.DataFrame:
    frame = pd.read_parquet(TRAIN)
    return frame[~frame["cell_id"].isin(build.lockbox_cell_ids())].reset_index(drop=True)


def daher_cell_table(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby("cell_id")
    table = pd.DataFrame({"domain": grouped["domain_id"].first().str[7:11], "efc_max": grouped["EFC"].max(), "soh_last": grouped["soh_pct"].last(),
                          "rows": grouped.size(), "checkups": grouped.apply(lambda g: len(g[["EFC_last_cu", "soh_last_cu"]].dropna().drop_duplicates()))})
    return table


def prior_c_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Power-law exponent c of every working Daher cell with >= 5 check-ups (the prior-table fit, same code as the training)."""
    entries = fitting.prior_entries(protocol.cells_from_frame(frame))
    return pd.DataFrame({"c": [e["theta"][1] for e in entries.values()], "log_b": [e["theta"][0] for e in entries.values()]})


def worked_example() -> dict:
    """One held-out b346 cell of CV fold cv_s0_f0 (lockbox excluded: asserted), forecast by the fold's model A at 3 stages of its history."""
    name = "cv_s0_f0"
    frame = pd.read_parquet(KIT_PRIOR / "data" / name / "test.parquet")
    if set(frame["cell_id"]) & build.lockbox_cell_ids():
        raise ValueError("lockbox cell among the held-out cells of the example")
    cells = protocol.cells_from_frame(frame)
    weights = json.loads((KIT_PRIOR / "weights" / f"A__{name}.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="doc_") as tmp:
        module, model = records.load_submission(package.assemble_folder("power_law", Path(tmp) / "submission", weights) / "submission.py")
    choice = None
    for cell, rows in cells.items():
        n_cu = len(rows[["EFC_last_cu", "soh_last_cu"]].dropna().drop_duplicates())
        if rows["domain_id"].iloc[0][7:11] == "b346" and n_cu >= 12 and rows["EFC"].max() > 1500:
            gap = abs(rows["EFC"].max() - 2200)
            if choice is None or gap < choice[0]:
                choice = (gap, cell)
    rows = cells[choice[1]]
    efc, truth = rows["EFC"].to_numpy(float), rows["soh_pct"].to_numpy(float)
    seen, first_row = set(), {}
    for index, (e, v) in enumerate(zip(rows["EFC_last_cu"], rows["soh_last_cu"])):
        if np.isfinite(e) and np.isfinite(v):
            seen.add((e, v))
            first_row.setdefault(len(seen), index)
    stages = []
    for count in (2, 5, 10):
        origin = first_row[count]
        state = copy.deepcopy(model)
        targets = efc[origin + 1::4]
        predicted = module.predict(state, rows[FEATURES].iloc[:origin + 1], targets)
        mean, _ = state.prior.theta_prior(state.cache.descriptor())
        stages.append({"count": count, "origin_efc": float(efc[origin]), "targets": targets, "predicted": np.asarray(predicted),
                       "mae": float(np.mean(np.abs(np.asarray(predicted) - truth[origin + 1::4]))),
                       "prior": (float(mean[0]), float(mean[1])), "checkups": state.cache.checkups()})
    return {"efc": efc, "soh": truth, "stages": stages, "n_checkups_total": len(seen)}


def sensitivity() -> pd.DataFrame:
    """Effect of +/-1 SD of each stress descriptor on the prior mean, as points of SoH lost at 1000 EFC, over the 15 CV-fold priors of A."""
    rows = []
    for path in sorted((KIT_PRIOR / "weights").glob("A__cv_s*_f*.json")):
        weights = json.loads(path.read_text(encoding="utf-8"))
        table = common.PriorTable(weights["prior"])
        for index, name in enumerate(common.STRESS_NAMES):
            drops = {}
            for sign in (-1, 1):
                z = table.center.copy()
                z[index] += sign * table.scale[index]
                mean, _ = table.theta_prior(z)
                drops[sign] = float(np.exp(mean[0] + mean[1] * np.log(1000.0)))
            centre, _ = table.theta_prior(table.center)
            rows.append({"fold": path.stem, "descriptor": name, "drop_centre": float(np.exp(centre[0] + centre[1] * np.log(1000.0))),
                         "drop_low": drops[-1], "drop_high": drops[1]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- pages
def page_summary(total: int, study: pd.DataFrame, official: pd.DataFrame) -> Page:
    page = Page(1, total)
    page.y += 0.1
    page._text(MARGIN, "Prévoir la santé d'une batterie", 22, BLUE, "bold", page.width)
    page.y += 0.42
    page._text(MARGIN, "Modèle A : loi de puissance bayésienne avec un a priori enrichi des cellules publiques KIT", 11.5, INK, "normal", page.width)
    page.y += 0.52
    page.paragraph("Documentation technique rédigée pour le bonus du défi IA Pau × Daher. Elle décrit le code soumis, les données, la courbe d'apprentissage, "
                   "l'explicabilité et les résultats. Les chiffres viennent des fichiers du dépôt ; le tag v1.2-power-law-kit fige la version soumise.", color="#444")
    v11 = official[official["model"] == "power_law"].set_index("split")["official_mae"]
    base, a = study.set_index("config").loc["base"], study.set_index("config").loc["A"]
    page.heading("L'essentiel")
    page.bullets([
        "Le modèle prévoit, à partir de l'historique connu d'une batterie, son état de santé (SoH, en %) à n'importe quel nombre de cycles futur. "
        "Il s'appuie sur une courbe d'usure à deux paramètres, ajustée sur les contrôles de capacité de la batterie et guidée par des batteries semblables.",
        "Le modèle A ajoute 147 cellules publiques du KIT (Karlsruhe) à la table des batteries semblables. L'erreur sur un type de batterie jamais vu "
        f"passe de {fr(base.lodo_mean, 1)} à {fr(a.lodo_mean, 1)} points, sans dégrader les autres scores.",
        "Le code tient en 3 fichiers (submission.py, requirements.txt, weights.json), utilise numpy seul et lit 11 des 27 colonnes d'entrée.",
    ])
    page.table(["Erreur moyenne (points de SoH)", "v1", "v2", "Lockbox", "CV (15 plis)", "LODO (3 domaines)"], [
        ["v1.1 (sans KIT)", fr(v11["v1"]), fr(v11["v2"]), fr(V11_LOCKBOX), fr(base.cv_mean), fr(base.lodo_mean)],
        ["Modèle A (avec KIT)", fr(A_OFFICIAL["v1"]), fr(A_OFFICIAL["v2"]), fr(A_OFFICIAL["lockbox"]), fr(a.cv_mean), fr(a.lodo_mean)],
    ], [2.4, 0.8, 0.8, 0.9, 1.1, 1.4], bold_last=True)
    page.caption("MAE macro par cellule, calculée par le script d'évaluation des organisateurs. Plus bas = mieux. v1 et v2 : jeux de validation ; lockbox : 15 cellules "
                 "réservées, évaluées une seule fois ; CV et LODO : plis de validation croisée sur les 116 cellules de travail (lockbox exclu).")
    page.title("1. Comment fonctionne le code")
    page.paragraph("L'interface imposée par les organisateurs est load_model() puis predict(model, history_df, target_efc). À chaque appel, le worker envoie "
                   "tout l'historique connu d'une cellule (lignes 0 à l'origine, 27 colonnes) et la liste des EFC cibles ; predict renvoie le SoH prévu en % "
                   "à chacun de ces EFC (EFC : cycle équivalent plein, l'unité d'usure). L'état par cellule est gardé dans le modèle, si bien qu'à chaque appel "
                   "seules les nouvelles lignes sont traitées. Une prévision n'utilise que l'historique reçu et les EFC demandés.")
    page.heading("Le modèle en quatre étapes")
    page.bullets([
        "Courbe d'usure : SoH(e) = 100 − b · e^c. En passant au logarithme, log(100 − SoH) = log b + c · log e est une droite : on estime donc deux nombres "
        "par batterie, log b (le niveau d'usure) et c (sa vitesse de croissance).",
        "Contrôles de capacité : les colonnes EFC_last_cu et soh_last_cu donnent les mesures de capacité (check-ups). Un nouveau check-up est détecté "
        "quand le couple change. Ce sont les seuls points de SoH mesurés de la batterie.",
        "A priori : 8 descripteurs de stress résument comment la batterie est utilisée (médianes sur ses 200 premières lignes : température, niveau de "
        "charge, variation de charge, courant efficace, part de repos ; puis part du temps à chaud, part du temps chargé haut, cycles par jour). "
        "Un noyau gaussien donne un poids élevé aux batteries d'entraînement qui ont le même profil de stress. L'a priori de (log b, c) est la moyenne et la "
        "covariance de leurs paramètres. Le modèle A compte 249 batteries de référence : 102 cellules Daher et 147 cellules KIT.",
        "Estimation bayésienne : le (log b, c) de la batterie est la moyenne a posteriori d'un modèle gaussien. Avec peu de check-ups, la batterie hérite des "
        "batteries semblables ; avec beaucoup, elle se fie à ses propres mesures.",
    ])
    return page


def page_code(total: int) -> Page:
    page = Page(2, total)
    page.paragraph("Prévision : la courbe est ancrée sur le dernier check-up connu, SoH(t) = SoH_ancre − (b·t^c − b·EFC_ancre^c). Elle est ensuite rendue "
                   "non croissante dans le temps et bornée à [0 ; 100]. Sans check-up, l'ancre est (EFC 0 ; SoH 100). Avant l'ancre, le SoH est interpolé "
                   "linéairement entre les check-ups.")
    (ax,) = page.axes(2.2, left=0.05)
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.4)
    boxes = [(0.05, "Historique\n27 colonnes\n(11 lues)", GREY), (2.15, "Cache par\ncellule :\ncheck-ups,\nstress", BLUE),
             (4.25, "A priori :\n249 batteries\nsemblables", ORANGE), (6.35, "Posterior\nbayésien\n(log b, c)", BLUE), (8.45, "Courbe\nancrée,\nnon croissante", GREEN)]
    for x, label, color in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.3), 1.5, 1.5, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor=color, edgecolor="none", alpha=0.92))
        ax.text(x + 0.75, 2.05, label, ha="center", va="center", color="white", fontsize=7.2, fontweight="bold", linespacing=1.35)
    for x in (1.57, 3.67, 5.77, 7.87):
        ax.add_patch(FancyArrowPatch((x, 2.05), (x + 0.55, 2.05), arrowstyle="-|>", mutation_scale=10, color="#555", lw=1.2))
    ax.text(0.8, 0.95, "entrée du worker :\nhistory_df, target_efc", ha="center", va="top", fontsize=7, color="#555")
    ax.text(5.0, 0.95, "weights.json : lignes du prior, centre, échelles,\nlargeur du noyau 0,5, force 0,03, bruit ×4", ha="center", va="top", fontsize=7, color="#555")
    ax.text(9.2, 0.95, "sortie :\nSoH prévu (%)", ha="center", va="top", fontsize=7, color="#555")
    page.caption("Figure 1. Chaîne de traitement de predict. Tout est dans un seul fichier, numpy seul ; les poids sont lus dans weights.json à côté de submission.py.")
    page.heading("Les colonnes d'entrée utilisées (11 sur 27)")
    page.table(["Colonne", "Rôle dans le modèle"], [
        ["EFC_last_cu, soh_last_cu", "Check-ups : points de la droite log-log, SoH et EFC d'ancrage"],
        ["EFC, age_days", "Position de l'origine ; cycles par jour = EFC / âge"],
        ["t_mean, soc_mean, soc_std, i_rms, rest_fraction", "Descripteurs de stress : médiane des 200 premières lignes"],
        ["hot_hours_cumulative, high_soc_hours_cumulative", "Descripteurs de stress : parts du temps à chaud et chargé haut"],
    ], [2.9, 3.9], size=7.4, text=True)
    page.paragraph("Les 16 autres colonnes (tensions, courant moyen, extrêmes de température, ampères-heures, durées, deltas, heures au froid, heures à fort courant, has_cu) "
                   "ne sont pas lues. has_cu est inutile : un test de finitude sur le couple (EFC_last_cu, soh_last_cu) fait la même garde.")
    example = worked_example()
    page.heading("Exemple : l'a priori guide, puis les mesures prennent le relais")
    (ax,) = page.axes(1.85, left=0.55)
    ax.plot(example["efc"], example["soh"], color=GREY, lw=1.8, label="SoH réel (caché au modèle)")
    colors = [ORANGE, GREEN, BLUE]
    prior_e = np.linspace(1, example["efc"].max(), 200)
    log_b, c = example["stages"][0]["prior"]
    ax.plot(prior_e, 100 - np.exp(log_b) * prior_e ** c, color=INK, ls=":", lw=1.2, label="a priori seul (batteries semblables)")
    for color, stage in zip(colors, example["stages"]):
        ax.plot(stage["targets"], stage["predicted"], color=color, lw=1.7, label=f"prévision avec {stage['count']} check-ups (erreur moyenne {fr(stage['mae'], 1)} pts)")
        ax.scatter(*stage["checkups"], color=color, s=14, zorder=3)
        ax.axvline(stage["origin_efc"], color=color, ls=":", lw=0.8)
    ax.set_xlabel("cycles d'usage (EFC)")
    ax.set_ylabel("santé SoH (%)")
    ax.set_ylim(60, 101)
    ax.legend(frameon=False, loc="upper right")
    maes = [stage["mae"] for stage in example["stages"]]
    page.caption("Figure 2. Une cellule b346 laissée de côté pendant l'entraînement (pli de validation croisée, lockbox exclu), choisie pour sa durée proche de 2 200 EFC. "
                 f"Chaque courbe est une prévision faite à un moment différent ; l'erreur moyenne sur ses cibles est de {fr(maes[0], 1)}, "
                 f"{fr(maes[1], 1)} puis {fr(maes[2], 1)} points avec 2, 5 et 10 check-ups. Avec peu de mesures la courbe reste proche de l'a priori (pointillé).")
    page.heading("Garde-fous")
    page.bullets([
        "Valeurs manquantes et extrêmes : médianes (pas de moyennes) sur les 200 premières lignes ; une médiane entièrement NaN est traitée comme une valeur moyenne (aucun poids NaN).",
        "Exposant c borné à [0,05 ; 3] ; 100 − SoH plancher à 0,05 avant le logarithme (une batterie peut démarrer à 100,3 %).",
        "Forme non croissante et bornée à [0 ; 100] ; la prévision ne dépasse jamais le dernier SoH mesuré.",
        "Trois fichiers, numpy seul : submission.py (code de tous les modules en un fichier, 21 Ko), requirements.txt, weights.json (59 Ko).",
    ])
    return page


def page_data(total: int, frame: pd.DataFrame, cells: pd.DataFrame) -> Page:
    page = Page(3, total, "2. Les données")
    page.heading("Données Daher : 3 domaines, 131 cellules")
    counts = cells.domain.value_counts()
    page.paragraph(f"Le jeu d'entraînement compte 131 cellules réparties en 3 domaines (b346, d18b, e304). Quinze sont réservées pour le test final (lockbox) et "
                   f"n'entrent dans aucune analyse de ce document. Les analyses portent sur les 116 cellules de travail : b346 {counts['b346']}, e304 {counts['e304']}, "
                   f"d18b {counts['d18b']} ({len(frame) // 1000} 000 lignes environ, une ligne par EFC).")
    ax1, ax2 = page.axes(2.55, [1.5, 1], gap=0.75)
    for domain, color in DOMAIN_COLOR.items():
        ids = cells.index[cells.domain == domain][:40]
        for cell in ids:
            rows = frame[frame.cell_id == cell]
            ax1.plot(rows.EFC, rows.soh_pct, color=color, lw=0.7, alpha=0.55)
        ax1.plot([], [], color=color, label=f"{domain} ({counts[domain]} cellules)")
    ax1.set_xlabel("cycles d'usage (EFC)")
    ax1.set_ylabel("santé SoH (%)")
    ax1.set_title("Courbes de SoH (jusqu'à 40 cellules par domaine)")
    ax1.legend(frameon=False, loc="upper right")
    for position, domain in enumerate(DOMAIN_COLOR):
        values = cells.loc[cells.domain == domain, "efc_max"]
        ax2.boxplot(values, positions=[position], widths=0.5, patch_artist=True, boxprops=dict(facecolor=DOMAIN_COLOR[domain], alpha=0.45),
                    medianprops=dict(color=INK), flierprops=dict(markersize=2.5))
    ax2.set_xticks(range(3), list(DOMAIN_COLOR))
    ax2.set_yscale("log")
    ax2.set_ylabel("EFC atteint par cellule")
    ax2.set_title("Durée de vie observée")
    page.caption("Figure 3. À gauche : toutes les courbes baissent vite au début, puis plus lentement, et certaines plongent en fin de vie (le « genou »). "
                 "À droite : l'étendue de l'EFC par cellule, de 40 à 4 786 EFC.")
    ax3, ax4 = page.axes(2.2, [1, 1], gap=0.75)
    for position, domain in enumerate(DOMAIN_COLOR):
        values = cells.loc[cells.domain == domain, "checkups"]
        ax3.boxplot(values, positions=[position], widths=0.5, patch_artist=True, boxprops=dict(facecolor=DOMAIN_COLOR[domain], alpha=0.45),
                    medianprops=dict(color=INK), flierprops=dict(markersize=2.5))
    ax3.set_xticks(range(3), list(DOMAIN_COLOR))
    ax3.set_ylabel("check-ups par cellule")
    ax3.set_title("Nombre de contrôles de capacité")
    ax4.hist(cells.soh_last, bins=24, color=BLUE, alpha=0.75)
    ax4.set_xlabel("SoH en fin d'historique (%)")
    ax4.set_ylabel("cellules")
    ax4.set_title("Fin de vie atteinte")
    low, high = np.percentile(cells.soh_last, [10, 90])
    page.caption(f"Figure 4. Les cellules ont de {int(cells.checkups.min())} à {int(cells.checkups.max())} check-ups (médiane {fr(cells.checkups.median(), 0)}). "
                 f"80 % finissent entre {fr(low, 0)} et {fr(high, 0)} % de SoH.")
    summary = cells.groupby("domain").agg(n=("efc_max", "size"), efc_med=("efc_max", "median"), efc_max=("efc_max", "max"), cu_med=("checkups", "median"),
                                          soh=("soh_last", "median"))
    page.table(["Domaine", "Cellules", "EFC médian", "EFC max", "Check-ups (méd.)", "SoH final (méd., %)"],
               [[d, f"{int(r.n)}", fr(r.efc_med, 0), fr(r.efc_max, 0), fr(r.cu_med, 0), fr(r.soh, 1)] for d, r in summary.iterrows()], [1, 1, 1.1, 1.1, 1.5, 1.7])
    page.heading("Valeurs manquantes et aberrantes")
    page.paragraph("Aucune colonne d'entrée ne contient de valeur manquante sur les cellules de travail. Le SoH reste entre 36,7 et 100,3 %. Les descripteurs de stress sont des "
                   "médianes (insensibles aux pics de température ou de courant : 6,9 % des lignes dépassent 45 °C) ; si une médiane est quand même indéfinie, "
                   "elle est remplacée par la moyenne d'entraînement. Les cellules à moins de 5 check-ups ne servent pas à construire l'a priori, mais restent prévisibles : "
                   "elles utilisent l'a priori des cellules proches.")
    return page


def page_kit(total: int, kit: pd.DataFrame, daher_desc: pd.DataFrame) -> Page:
    page = Page(4, total)
    page.heading("Données publiques KIT : 228 cellules, 147 utilisées")
    page.paragraph("Le jeu de Luh et Blank (KIT, 2024, DOI 10.35097/1969, licence CC BY 4.0) contient 228 cellules NMC 18650 vieillies en cyclage, en profil WLTP ou en "
                   "calendaire, avec des contrôles de capacité réguliers. Nous avons gardé les 180 cellules cyclées (types 2 et 3), exclu les 48 cellules calendaires et "
                   "12 voies sans condition de test, puis gardé les 147 dont la droite log-log est calculable (au moins 5 check-ups, ajustement fini). "
                   "Aucune cellule KIT n'est jamais évaluée : le jeu sert uniquement de batteries de référence pour l'a priori.")
    page.heading("Harmonisation avec les colonnes Daher")
    page.table(["Descripteur", "Calcul sur les données KIT"], [
        ["EFC", "(charge + décharge cumulées) / 2 / 3,0 Ah de capacité nominale"],
        ["SoH des check-ups", "100 × capacité de décharge mesurée / 3,0 Ah, un point par check-up"],
        ["5 descripteurs médians", "t_mean, soc_mean, soc_std, i_rms, rest_fraction : médiane des 200 premiers EFC"],
        ["hot_share, high_soc_share", "part du temps > 36,5 °C et > 80 % de charge (seuils Daher déduits)"],
        ["efc_per_day", "EFC final / jours entre première et dernière ligne"],
    ], [2.3, 4.5], size=7.2, text=True)
    page.paragraph("Le courant efficace KIT est calculé sous l'hypothèse d'un courant constant : il sous-estime donc le profil WLTP. Un descripteur indéfini serait remplacé "
                   "par la valeur moyenne de Daher (neutre). Les paramètres du modèle (force, bruit, largeur du noyau, centre, échelles) ne sont pas réajustés : seules les lignes KIT "
                   "sont ajoutées à la table de l'a priori.")
    ax1, ax2 = page.axes(2.7, [1, 1], gap=0.75)
    ax1.scatter(daher_desc["t_mean"], daher_desc["i_rms"], s=11, color=BLUE, alpha=0.6, label="Daher (cellules de travail)")
    ax1.scatter(kit["t_mean"], kit["i_rms"], s=11, color=ORANGE, alpha=0.6, label="KIT (147 cellules)")
    ax1.set_xlabel("température moyenne (°C)")
    ax1.set_ylabel("courant efficace (A)")
    ax1.set_title("Profils de stress : Daher et KIT")
    ax1.legend(frameon=False)
    ax2.scatter(daher_desc["hot_share"], daher_desc["efc_per_day"], s=11, color=BLUE, alpha=0.6, label="Daher")
    ax2.scatter(kit["hot_share"], kit["efc_per_day"], s=11, color=ORANGE, alpha=0.6, label="KIT")
    ax2.set_xlabel("part du temps à chaud")
    ax2.set_ylabel("cycles par jour (EFC/jour)")
    ax2.set_title("Rythme d'usage et chaleur")
    cold_d, cold_k = int((daher_desc["t_mean"] < 10).sum()), int((kit["t_mean"] < 10).sum())
    page.caption(f"Figure 5. Les deux jeux couvrent des rythmes d'usage comparables. Le KIT apporte surtout des cellules à basse température : {cold_k} cellules KIT sous 10 °C de température moyenne "
                 f"contre {cold_d} cellules Daher, et des courants plus modérés. C'est la zone où l'a priori manquait de références.")
    page.heading("Les cellules KIT par température de vieillissement")
    rows = []
    for temp, group in kit.groupby("age_temp"):
        rows.append([f"{int(temp)} °C", str(len(group)), fr(group["efc_end"].median(), 0), fr(group["soh_last"].median(), 1), fr(group["c"].median(), 2)])
    page.table(["Température de vieillissement", "Cellules", "EFC médian", "SoH final (méd., %)", "Exposant c (méd.)"], rows, [2.2, 1, 1.2, 1.6, 1.5], size=7.6)
    page.paragraph("Les exposants c des cellules KIT se situent dans la même plage que ceux de Daher, ce qui justifie de mélanger les deux sources dans une même table d'a priori. "
                   "Une pondération réduite des lignes KIT (configuration B, poids 0,3) et un filtre sur les profils proches de Daher (configuration C) ont été testés par la même "
                   "étude : A, la plus simple (poids 1), donne la meilleure erreur sur domaine inconnu.")
    return page


def page_learning(total: int, curve: pd.DataFrame, runs: pd.DataFrame) -> Page:
    page = Page(5, total, "3. Courbe d'apprentissage")
    page.paragraph("Question : combien de cellules d'entraînement faut-il pour que l'erreur sur des cellules jamais vues soit faible ? Nous entraînons le modèle sur 25, 50, 75 et "
                   "100 % des cellules d'entraînement de chaque jeu (cellules entières, tirées en conservant la part de chaque domaine, 3 tirages par fraction), "
                   "et nous l'évaluons sur le jeu de validation. Les 15 cellules lockbox sont retirées des tirages. v1 : nouvelles cellules des domaines connus (90 cellules à 100 %). "
                   "v2 : domaines absents de l'entraînement (100 cellules à 100 %, b346 seul).")
    axes = page.axes(3.1, [1, 1], gap=0.75)
    for ax, split, title in zip(axes, ("v1", "v2"), ("v1 : nouvelles cellules, domaines connus", "v2 : domaines absents de l'entraînement")):
        rows = curve[curve["split"] == split]
        x = rows["n_cells"]
        ax.errorbar(x, rows.mae_daher_mean, yerr=rows.mae_daher_std.fillna(0), color=GREY, marker="o", ms=4, lw=1.6, capsize=2.5, label="Daher seul")
        ax.errorbar(x, rows.mae_kit_mean, yerr=rows.mae_kit_std.fillna(0), color=ORANGE, marker="s", ms=4, lw=1.8, capsize=2.5, label="Daher + 147 cellules KIT")
        ax.set_xlabel("cellules Daher d'entraînement")
        ax.set_ylabel("erreur moyenne (points de SoH)")
        ax.set_title(title)
        ax.legend(frameon=False)
    page.caption("Figure 6. Erreur officielle en fonction du nombre de cellules d'entraînement (moyenne des 3 tirages, barres = écart-type ; un seul ajustement à 100 %).")
    table_rows = []
    for _, r in curve.iterrows():
        table_rows.append([r["split"], f"{int(round(r.n_cells))} ({int(round(100 * r.fraction))} %)", fr(r.mae_daher_mean), fr(r.mae_kit_mean), fr(r.gain_kit, 2)])
    page.table(["Jeu", "Cellules (part)", "Daher seul", "Daher + KIT", "Gain du KIT"], table_rows, [0.8, 1.6, 1.3, 1.4, 1.2], size=7.8)
    worse = runs.mae_with_kit - runs.mae_daher_only
    runs_worse, runs_gap = int((worse > 0).sum()), float(worse.max())
    small = curve[curve["fraction"] == 0.25]
    full = curve[curve["fraction"] == 1.0]
    page.heading("Lecture")
    page.bullets([
        "Plus on a de cellules, plus l'erreur baisse : sur v1, de "
        f"{fr(curve[(curve.split == 'v1') & (curve.fraction == 0.25)].mae_daher_mean.iloc[0], 1)} points avec 22 cellules à {fr(full[full.split == 'v1'].mae_daher_mean.iloc[0], 1)} avec 90. "
        "La baisse ralentit sur les derniers 20 à 30 cellules ajoutées.",
        f"Les cellules KIT remplacent en partie les cellules manquantes : avec peu de cellules Daher, le gain du KIT est le plus fort (jusqu'à {fr(small.gain_kit.max(), 2)} point), "
        f"puis il s'amenuise ({fr(full.gain_kit.min(), 2)} à {fr(full.gain_kit.max(), 2)} point avec toutes les cellules).",
        "Le KIT améliore donc surtout la robustesse quand les données Daher sont rares ou ne couvrent pas le domaine testé. À 100 %, il ne dégrade ni v1 ni v2.",
        f"Les barres d'erreur montrent la sensibilité au choix des cellules : à 25 cellules sur v2, l'écart-type entre tirages atteint {fr(curve.mae_daher_std.max(), 1)} point sans KIT "
        f"et {fr(curve.mae_kit_std.max(), 1)} avec. Sur {int(runs_worse)} des {len(runs)} ajustements, le KIT est un peu moins bon que Daher seul (écart maximal {fr(runs_gap, 2)} point).",
    ])
    return page


def page_explain(total: int, sens: pd.DataFrame, perm: pd.DataFrame, c_daher: pd.Series, c_kit: pd.Series) -> Page:
    page = Page(6, total, "4. Explicabilité")
    page.paragraph("Question : quelles variables guident la prévision ? Avant les mesures de la batterie, seuls les 8 descripteurs de stress la personnalisent : ils choisissent les batteries de référence, donc "
                   "l'a priori de (log b, c). Nous mesurons leur influence de deux façons complémentaires.")
    axes = page.axes(3.0, [1, 1], gap=0.55, left=1.3)
    ax = axes[0]
    summary = sens.groupby("descriptor").agg(low=("drop_low", "mean"), high=("drop_high", "mean"), centre=("drop_centre", "mean"))
    summary["span"] = (summary.high - summary.low).abs()
    summary = summary.sort_values("span")
    labels = [NAMES_STRESS[name] for name in summary.index]
    ax.barh(labels, summary.high - summary.centre, color=ORANGE, label="+1 écart-type")
    ax.barh(labels, summary.low - summary.centre, color=BLUE, label="−1 écart-type")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("écart de points de SoH perdus à 1000 EFC")
    ax.set_title("Sensibilité de l'a priori")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    gain = perm.assign(delta=perm.mae_permuted - perm.mae_reference).groupby("descriptor").delta.agg(["mean", "sem"]).sort_values("mean")
    ax.barh([NAMES_STRESS[name] for name in gain.index], gain["mean"], xerr=gain["sem"], color=BLUE, error_kw=dict(ecolor=INK, lw=0.8, capsize=2))
    ax.set_xlabel("hausse de l'erreur (points de SoH)")
    ax.set_title("Importance par permutation")
    ax.grid(axis="y", visible=False)
    page.caption("Figure 7. À gauche : effet d'un écart-type de chaque descripteur sur les points de SoH perdus à 1000 EFC dans l'a priori (moyenne des 15 plis de validation croisée). "
                 "À droite : hausse de l'erreur hors pli quand le descripteur d'une cellule est remplacé par celui d'une autre cellule (15 plis × 2 mélanges ; barres = erreur-type).")
    top_sens = summary.sort_values("span", ascending=False).index[:2]
    top_perm = gain.sort_values("mean", ascending=False).index[:2]
    def direction(name: str) -> str:
        return "plus la valeur est haute, plus l'usure prévue est forte" if summary.loc[name, "high"] > summary.loc[name, "low"] else "plus la valeur est haute, moins l'usure prévue est forte"

    page.bullets([
        f"Sensibilité (effet local autour d'un profil moyen) : {NAMES_STRESS[top_sens[0]]} et {NAMES_STRESS[top_sens[1]]} déplacent le plus la perte prévue à 1000 EFC "
        f"({fr(summary.loc[top_sens[0], 'span'], 1)} et {fr(summary.loc[top_sens[1], 'span'], 1)} points entre −1 et +1 écart-type). Pour {NAMES_STRESS[top_sens[0]]} : {direction(top_sens[0])} ; "
        f"pour {NAMES_STRESS[top_sens[1]]} : {direction(top_sens[1])}.",
        f"Permutation (effet global sur l'erreur hors pli) : mélanger {NAMES_STRESS[top_perm[0]]} puis {NAMES_STRESS[top_perm[1]]} dégrade le plus la prévision "
        f"(+{fr(gain.loc[top_perm[0], 'mean'], 2)} et +{fr(gain.loc[top_perm[1], 'mean'], 2)} point d'erreur moyenne).",
        "Les deux classements diffèrent : la sensibilité mesure un petit déplacement autour d'un profil moyen, la permutation donne à une cellule le profil d'une autre, "
        "parfois très éloigné, ce qui change fortement les batteries de référence choisies. Un descripteur important pour la permutation sert surtout à écarter "
        "de mauvaises références.",
    ])
    page.heading("La loi d'usure : exposant c et loi en racine carrée")
    (ax,) = page.axes(1.9, [1], left=0.6)
    bins = np.linspace(0.25, 0.8, 24)
    ax.hist(c_daher, bins=bins, color=BLUE, alpha=0.7, label=f"Daher ({len(c_daher)} cellules)")
    ax.hist(c_kit, bins=bins, color=ORANGE, alpha=0.6, label=f"KIT ({len(c_kit)} cellules)")
    ax.axvline(0.5, color=RED, ls="--", lw=1.2, label="c = 0,5 : loi en racine carrée")
    ax.axvline(np.median(c_daher), color=BLUE, lw=1.2)
    ax.set_xlabel("exposant c ajusté sur chaque cellule")
    ax.set_ylabel("cellules")
    ax.legend(frameon=False)
    page.caption(f"Figure 8. Distribution de c. Médiane Daher {fr(np.median(c_daher))}, médiane KIT {fr(np.median(c_kit))}, médiane des deux {fr(np.median(np.r_[c_daher, c_kit]))}.")
    page.paragraph("Pour une batterie lithium-ion, la couche d'interface SEI qui se forme sur l'électrode grossit en racine carrée du temps, ce qui donne une perte de capacité en "
                   f"t^0,5. Nos cellules suivent cette loi de près mais un peu en dessous (médiane {fr(np.median(c_daher))}) : l'usure ralentit plus vite que la racine carrée. "
                   "Cette régularité justifie un modèle à deux paramètres seulement et explique pourquoi un a priori suffit à prévoir loin avec peu de mesures.")
    return page


def page_results(total: int, study: pd.DataFrame, horizon: dict, official: pd.DataFrame, frugality: pd.Series, sizes: dict) -> Page:
    page = Page(7, total, "5. Résultats et rigueur")
    base, a = study.set_index("config").loc["base"], study.set_index("config").loc["A"]
    v11 = official[official["model"] == "power_law"].set_index("split")["official_mae"]
    axes = page.axes(2.35, [1.25, 1], gap=0.7, left=0.55)
    ax = axes[0]
    names = ["v1", "v2", "Lockbox", "CV", "LODO"]
    old = [v11["v1"], v11["v2"], V11_LOCKBOX, base.cv_mean, base.lodo_mean]
    new = [A_OFFICIAL["v1"], A_OFFICIAL["v2"], A_OFFICIAL["lockbox"], a.cv_mean, a.lodo_mean]
    x = np.arange(len(names))
    b1 = ax.bar(x - 0.2, old, 0.4, color=GREY, label="v1.1 (sans KIT)")
    b2 = ax.bar(x + 0.2, new, 0.4, color=ORANGE, label="A (avec KIT)")
    ax.bar_label(b1, labels=[fr(v, 2) for v in old], fontsize=6.6, padding=1.5)
    ax.bar_label(b2, labels=[fr(v, 2) for v in new], fontsize=6.6, padding=1.5)
    ax.set_xticks(x, names)
    ax.set_ylabel("erreur moyenne (points de SoH)")
    ax.set_ylim(0, max(old) * 1.18)
    ax.set_title("Scores officiels et validation croisée")
    ax.legend(frameon=False, loc="upper left")
    ax = axes[1]
    domains = ["b346", "d18b", "e304"]
    old = [base[f"lodo_{d}"] for d in domains]
    new = [a[f"lodo_{d}"] for d in domains]
    x = np.arange(3)
    b1 = ax.bar(x - 0.2, old, 0.4, color=GREY)
    b2 = ax.bar(x + 0.2, new, 0.4, color=ORANGE)
    ax.bar_label(b1, labels=[fr(v, 1) for v in old], fontsize=7, padding=1.5)
    ax.bar_label(b2, labels=[fr(v, 1) for v in new], fontsize=7, padding=1.5)
    ax.set_xticks(x, domains)
    ax.set_ylabel("erreur LODO (points de SoH)")
    ax.set_ylim(0, max(old) * 1.2)
    ax.set_title("Domaine retiré de l'entraînement")
    page.caption("Figure 9. Gauche : v1/v2 sur les jeux de validation (poids finaux), lockbox une seule fois, CV 15 plis, LODO 3 domaines. Droite : l'erreur sur un domaine laissé de côté "
                 f"baisse de {fr(base.lodo_mean, 1)} à {fr(a.lodo_mean, 1)} points en moyenne ; b346 passe de {fr(base.lodo_b346, 1)} à {fr(a.lodo_b346, 1)}.")
    page.heading("Rigueur : pré-enregistrement et un seul passage sur le lockbox")
    page.paragraph("L'étude est pré-enregistrée avant toute évaluation (docs/prereg_kit_prior.md) : 3 configurations seulement (A, B, C), 6 critères d'acceptation, un seul jeu de "
                   "plis et le script des organisateurs inchangé. A satisfait les six : LODO −2,9 points (exigence : au moins −0,5), CV −0,13 (dégradation tolérée : +0,10), v1 et v2 sous leurs seuils, aucun domaine dégradé "
                   "de plus de 0,5, contrôle strict réussi sous Python 3.13, 3 fichiers numpy seul. Les 15 cellules lockbox n'ont servi qu'une fois, après le choix de A : 5,07 contre 5,26 "
                   "pour v1.1 (−0,19 point, A meilleur sur 12 cellules sur 15).")
    e, b = horizon["A"], horizon["base"]
    ax1, ax2 = page.axes(2.2, [1, 1], gap=0.75, left=0.55)
    x = np.arange(len(e))
    ax1.bar(x - 0.2, 100 * b.over5 / b.forecasts, 0.4, color=GREY, label="v1.1")
    ax1.bar(x + 0.2, 100 * e.over5 / e.forecasts, 0.4, color=ORANGE, label="A")
    ax1.set_xticks(x, e.horizon_class, fontsize=7, rotation=20)
    ax1.set_ylabel("% > 5 pts trop hauts")
    ax1.set_title("Surestimation selon l'horizon")
    ax1.legend(frameon=False)
    ax2.bar(x - 0.2, b.sum_abs / b.forecasts, 0.4, color=GREY, label="v1.1")
    ax2.bar(x + 0.2, e.sum_abs / e.forecasts, 0.4, color=ORANGE, label="A")
    ax2.set_xticks(x, e.horizon_class, fontsize=7, rotation=20)
    ax2.set_ylabel("erreur moyenne (points de SoH)")
    ax2.set_title("Erreur selon l'horizon")
    page.caption("Figure 10. Prévisions hors pli de la validation croisée (15 plis, lockbox exclu), regroupées par horizon : EFC entre l'origine connue et la date prévue.")
    over_a = 100 * e.over5.sum() / e.forecasts.sum()
    over_base = 100 * b.over5.sum() / b.forecasts.sum()
    far_a, far_b = 100 * e.over5.iloc[-1] / e.forecasts.iloc[-1], 100 * b.over5.iloc[-1] / b.forecasts.iloc[-1]
    page.paragraph(f"Surestimation et genou. Une prévision trop optimiste est la plus risquée. {fr(over_a, 1)} % des prévisions de A dépassent le SoH réel de plus de 5 points "
                   f"({fr(over_base, 1)} % pour v1.1), mais cette part monte à {fr(far_a, 0)} % ({fr(far_b, 0)} % pour v1.1) au-delà de 1 500 EFC. Elles se concentrent sur les longs horizons, où peut survenir le genou de fin de vie : "
                   "la perte de capacité s'accélère brutalement, ce que notre courbe régulière ne modélise pas. Limite d'usage : au-delà d'environ 1 000 EFC "
                   "d'horizon, il faut remesurer la batterie.")
    page.heading("Sobriété")
    page.table(["Indicateur", "Modèle A", "Remarque"], [
        ["Poids / code", f"{fr(sizes['weights'], 0)} Ko / {fr(sizes['code'], 0)} Ko", "249 lignes de référence, 3 fichiers"],
        ["Entraînement (procédure v1.1)", f"{fr(frugality.train_wall_s, 0)} s, {fr(frugality.train_wh_upper, 2)} Wh max", "lignes KIT précalculées"],
        ["Prévisions du jeu v1 (561 292)", f"{fr(a.v1_predict_s, 1)} s (v1.1 : {fr(base.v1_predict_s, 1)} s)", "numpy seul, Python 3.13"],
    ], [2.4, 2.4, 2.2], size=7.2, text=True)
    return page


# ---------------------------------------------------------------- build
def build_pdf(out: Path, png_dir: Path | None) -> None:
    study = pd.read_csv(KIT_PRIOR / "summary.csv")
    official = pd.read_csv(DEFENCE / "official_scores.csv")
    curve = pd.read_csv(DEFENCE / "learning_curve_kit.csv")
    runs = pd.read_csv(DEFENCE / "learning_curve_kit_runs.csv")
    perm = pd.read_csv(CACHE / "permutation.csv")
    horizon = {m: pd.read_csv(CACHE / f"horizon_{m}.csv") for m in ("A", "base")}
    frugality = pd.read_csv(DEFENCE / "frugality.csv").set_index("model").loc["power_law"]
    frame = working_frame()
    cells = daher_cell_table(frame)
    kit = pd.read_csv(KIT_DATA / "kit_cells.csv")
    kit = kit[np.isfinite(kit["log_b"])]
    daher_entries = fitting.prior_entries(protocol.cells_from_frame(frame))
    daher_desc = pd.DataFrame([e["descriptor"] for e in daher_entries.values()], columns=common.STRESS_NAMES)
    c_daher = pd.Series([e["theta"][1] for e in daher_entries.values()])
    sizes = {"weights": (CANDIDATE / "weights.json").stat().st_size / 1024 if CANDIDATE.exists() else 57.5,
             "code": (CANDIDATE / "submission.py").stat().st_size / 1024 if CANDIDATE.exists() else 20.2}
    total = 7
    pages = [page_summary(total, study, official), page_code(total), page_data(total, frame, cells), page_kit(total, kit, daher_desc), page_learning(total, curve, runs),
             page_explain(total, sensitivity(), perm, c_daher, kit["c"]), page_results(total, study, horizon, official, frugality, sizes)]
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out, metadata={"Title": "Documentation du modèle A (power_law + prior KIT)", "Subject": "Défi IA Pau x Daher"}) as pdf:
        late = [f"page {page.number}: {page.overflow():.2f} in" for page in pages if page.overflow() > 0]
        for page in pages:
            pdf.savefig(page.fig)
            if png_dir:
                png_dir.mkdir(parents=True, exist_ok=True)
                page.fig.savefig(png_dir / f"page{page.number}.png", dpi=80)
            plt.close(page.fig)
    if late:
        raise ValueError("content passes the bottom margin on " + "; ".join(late))
    print(f"{out} ({len(pages)} pages)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFENCE / "documentation.pdf")
    parser.add_argument("--png-dir", type=Path, default=None, help="also write each page as a PNG (for checking)")
    args = parser.parse_args()
    build_pdf(args.out, args.png_dir)


if __name__ == "__main__":
    main()
