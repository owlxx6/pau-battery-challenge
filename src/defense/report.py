"""defence_report.md: the defence material in one French document, built from the CSVs and figures of the other modules.

    python -m src.defense.report [--results results/defence]

Reads official_scores.csv, accuracy_long.csv, per_cell.csv, learning_curve.csv, learning_curve_runs.csv, frugality.csv,
frugality_machine.json and demo_cells.csv, and writes defence_report.md next to the three figures it embeds (fig1_precision_horizon.png,
fig2_learning_curve.png, fig3_demo_forecasts.png). Every number of the text comes from those files; the sentences that interpret them
check the numbers they rely on and refuse to be written when the data say otherwise.
"""
import argparse
import datetime
import json
from pathlib import Path

import pandas as pd

from src.defense.accuracy import BUCKET_LABELS
from src.defense.plots import fr

NAMES = {"mean_rate": "mean_rate (référence du kit)", "power_law": "power_law (soumission)", "hybrid": "hybride (residual_ml + power_law)"}
SHORT = {"mean_rate": "mean_rate", "power_law": "power_law", "hybrid": "hybride"}
LODO_POWER_LAW = {"b346": 11.8944, "d18b": 8.4983, "e304": 5.3321, "mean": 8.5749}  # src/forecast/power_law_v2_report.txt, power_law row
FIGURES = ("fig1_precision_horizon.png", "fig2_learning_curve.png", "fig3_demo_forecasts.png")


def table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(headers))) + "|"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def cell(long: pd.DataFrame, model: str, split: str, domain: str = "ALL", bucket: str = "ALL") -> pd.Series:
    part = long[(long["model"] == model) & (long["split"] == split) & (long["domain"] == domain) & (long["horizon_bucket"] == bucket)]
    if len(part) != 1:
        raise KeyError(f"expected one accuracy row for {model}/{split}/{domain}/{bucket}, found {len(part)}")
    return part.iloc[0]


def key_numbers(scores: pd.DataFrame, long: pd.DataFrame) -> str:
    rows = []
    for model in NAMES:
        for split in ("v1", "v2"):
            row, overall = scores[(scores["model"] == model) & (scores["split"] == split)].iloc[0], cell(long, model, split)
            rows.append([NAMES[model], split, fr(row["official_mae"], 2), fr(overall["within2_pct"], 0) + " %", fr(overall["within5_pct"], 0) + " %",
                         fr(overall["within2_macro_cell_pct"], 0) + " %", fr(overall["within5_macro_cell_pct"], 0) + " %"])
    return table(["Modèle", "Lot", "MAE officiel (points)", "à ±2 pts (prévisions)", "à ±5 pts (prévisions)", "à ±2 pts (moy. cellules)", "à ±5 pts (moy. cellules)"], rows)


def domain_table(scores: pd.DataFrame, long: pd.DataFrame) -> str:
    rows = []
    for model in NAMES:
        for split in ("v1", "v2"):
            row = [SHORT[model], split]
            for domain in ("b346", "d18b", "e304"):
                part = long[(long["model"] == model) & (long["split"] == split) & (long["domain"] == domain) & (long["horizon_bucket"] == "ALL")]
                if part.empty:
                    row.append("–")
                else:
                    item = part.iloc[0]
                    row.append(f"{fr(item['mae_macro_cell'], 1)} · {fr(item['within5_pct'], 0)} % ({int(item['cells'])})")
            rows.append(row)
    return table(["Modèle", "Lot", "b346", "d18b", "e304"], rows)


def horizon_table(long: pd.DataFrame, models=("power_law", "hybrid")) -> str:
    rows = []
    for model in models:
        for split in ("v1", "v2"):
            rows.append([SHORT[model], split] + [f"{fr(cell(long, model, split, 'ALL', b)['mae_macro_cell'], 1)} · {fr(cell(long, model, split, 'ALL', b)['within5_pct'], 0)} %"
                                                  for b in BUCKET_LABELS])
    share = [100 * cell(long, "power_law", "v1", "ALL", b)["forecasts"] / cell(long, "power_law", "v1")["forecasts"] for b in BUCKET_LABELS]
    rows.append(["part des prévisions", "v1"] + [fr(value, 0) + " %" for value in share])
    return table(["Modèle", "Lot"] + [f"{b} EFC" for b in BUCKET_LABELS], rows)


def learning_table(curve: pd.DataFrame) -> str:
    rows = []
    for split in ("v1", "v2"):
        for _, row in curve[curve["split"] == split].sort_values("fraction").iterrows():
            spread = "" if pd.isna(row["mae_std"]) else f" ± {fr(row['mae_std'], 2)}"
            rows.append([split, f"{100 * row['fraction']:.0f} %", f"{row['n_cells']:.0f}", fr(row["mae_mean"], 2) + spread, fr(row["mae_min"], 2) + " – " + fr(row["mae_max"], 2)])
    return table(["Lot", "Cellules utilisées", "Nombre", "MAE officiel (moyenne ± écart-type, 3 tirages)", "min – max"], rows)


def net_time(value: float) -> str:
    return "≈ 0" if value < 0.05 else fr(value, 1)


def frugality_tables(frugal: pd.DataFrame, machine: dict) -> str:
    f = frugal.set_index("model")
    rows = []
    for model in NAMES:
        r = f.loc[model]
        rows.append([SHORT[model], fr(r["train_wall_s"], 0) + " s", fr(r["train_cpu_s"], 0) + " s", fr(r["predict_v1_s"], 1) + " s", net_time(r["predict_v1_net_of_harness_s"]) + " s",
                     fr(r["predict_v2_s"], 1) + " s", net_time(r["predict_v2_net_of_harness_s"]) + " s", fr(r["predict_v1_peak_ram_mb"], 0) + " Mo",
                     fr(r["weights_kb"], 0 if r["weights_kb"] >= 10 else 2) + " Ko"])
    first = table(["Modèle", "Entraînement (durée)", "Entraînement (CPU)", "Prédiction v1", "dont net du plancher", "Prédiction v2", "dont net du plancher", "RAM max (worker v1)", "weights.json"], rows)
    energy = []
    for model in NAMES:
        r = f.loc[model]
        energy.append([SHORT[model], fr(r["train_wh_upper"], 2), fr(r["train_wh_share"], 3), fr(r["predict_v1_wh_upper"], 3), fr(r["predict_v2_wh_upper"], 3),
                       fr(r["predict_v1_mwh_per_1000_forecasts_upper"], 2)])
    second = table(["Modèle", "Entraînement, borne haute (Wh)", "Entraînement, borne basse (Wh)", "Prédiction v1, borne haute (Wh)", "Prédiction v2, borne haute (Wh)",
                    "mWh pour 1 000 prévisions (borne haute, v1)"], energy)
    return first + "\n\n" + second


def short_and_long_cells(per_cell: pd.DataFrame, split: str, model: str = "power_law") -> tuple[float, float]:
    """Mean cell MAE of the half of the cells with the fewest forecasts (the shortest cells) and of the half with the most."""
    part = per_cell[(per_cell["model"] == model) & (per_cell["split"] == split)]
    middle = part["forecasts"].median()
    return float(part[part["forecasts"] < middle]["mae"].mean()), float(part[part["forecasts"] >= middle]["mae"].mean())


def takeaways(scores: pd.DataFrame, long: pd.DataFrame, per_cell: pd.DataFrame, curve: pd.DataFrame, frugal: pd.DataFrame) -> list[str]:
    s = scores.set_index(["model", "split"])["official_mae"]
    f = frugal.set_index("model")
    ratio_kit = [s["mean_rate", sp] / s["power_law", sp] for sp in ("v1", "v2")]
    if min(ratio_kit) < 3:
        raise ValueError("the first takeaway says power_law is several times better than the kit baseline")
    if not (s["hybrid", "v1"] < s["power_law", "v1"] and s["hybrid", "v2"] > s["power_law", "v2"]):
        raise ValueError("the first takeaway says the hybrid wins on v1 and loses on v2 against power_law")
    pl = {sp: cell(long, "power_law", sp) for sp in ("v1", "v2")}
    near = {sp: cell(long, "power_law", sp, "ALL", "0-50")["mae_macro_cell"] for sp in ("v1", "v2")}
    far = {sp: cell(long, "power_law", sp, "ALL", ">300")["mae_macro_cell"] for sp in ("v1", "v2")}
    if not all(far[sp] > near[sp] for sp in far):
        raise ValueError("the third takeaway says the error grows with the horizon")
    short = {sp: short_and_long_cells(per_cell, sp) for sp in ("v1", "v2")}
    if not all(short[sp][0] > short[sp][1] for sp in short):
        raise ValueError("the second takeaway says the shortest cells are the hardest")
    share_far = 100 * cell(long, "power_law", "v1", "ALL", ">300")["forecasts"] / pl["v1"]["forecasts"]
    mae = {sp: curve[curve["split"] == sp].set_index("fraction")["mae_mean"] for sp in ("v1", "v2")}
    if not all(mae[sp][0.25] > mae[sp][0.5] > mae[sp][1.0] for sp in mae):
        raise ValueError("the fourth takeaway says more training cells lower the error")
    train_ratio = f.loc["hybrid", "train_wall_s"] / f.loc["power_law", "train_wall_s"]
    predict_ratio = f.loc["hybrid", "predict_v1_s"] / f.loc["power_law", "predict_v1_s"]
    energy_ratio = (f.loc["hybrid", "train_wh_upper"] + f.loc["hybrid", "predict_v1_wh_upper"]) / (f.loc["power_law", "train_wh_upper"] + f.loc["power_law", "predict_v1_wh_upper"])
    if min(train_ratio, predict_ratio, energy_ratio) <= 1:
        raise ValueError("the fifth takeaway says the hybrid costs more than power_law")
    return [
        f"**`power_law` est la soumission la plus sûre.** MAE officiel de {fr(s['power_law', 'v1'], 2)} (v1) et {fr(s['power_law', 'v2'], 2)} (v2), soit {fr(ratio_kit[0], 1)} et "
        f"{fr(ratio_kit[1], 1)} fois mieux que la référence du kit ({fr(s['mean_rate', 'v1'], 1)} et {fr(s['mean_rate', 'v2'], 1)}). L'hybride est meilleur en v1 ({fr(s['hybrid', 'v1'], 2)}) "
        f"mais moins bon en v2 ({fr(s['hybrid', 'v2'], 2)} contre {fr(s['power_law', 'v2'], 2)}) : sur des domaines absents de l'entraînement, `power_law` fait au moins aussi bien, d'où le choix.",
        f"**{fr(pl['v1']['within5_pct'], 0)} % (v1) à {fr(pl['v2']['within5_pct'], 0)} % (v2) des prévisions sont à moins de 5 points de la réalité** ({fr(pl['v1']['within2_pct'], 0)} % et "
        f"{fr(pl['v2']['within2_pct'], 0)} % à moins de 2 points). Par cellule, comme le score officiel, ces taux tombent à {fr(pl['v1']['within5_macro_cell_pct'], 0)} % et "
        f"{fr(pl['v2']['within5_macro_cell_pct'], 0)} % : les cellules courtes, qui ont peu de contrôles, sont bien plus difficiles (MAE moyen de {fr(short['v1'][0], 1)} contre "
        f"{fr(short['v1'][1], 1)} pour les cellules longues en v1, {fr(short['v2'][0], 1)} contre {fr(short['v2'][1], 1)} en v2).",
        f"**L'erreur croît avec l'horizon.** Par cellule, le MAE de `power_law` passe de {fr(near['v1'], 1)} (0–50 EFC devant l'origine) à {fr(far['v1'], 1)} (plus de 300 EFC) en v1, "
        f"et de {fr(near['v2'], 1)} à {fr(far['v2'], 1)} en v2. Les prévisions lointaines sont {fr(share_far, 0)} % de celles que le scoreur demande : c'est là que se joue le score.",
        f"**Plus de données aident, mais la courbe s'aplatit.** De 25 % à 100 % des cellules d'entraînement, le MAE de `power_law` passe de {fr(mae['v1'][0.25], 2)} à {fr(mae['v1'][1.0], 2)} en v1 "
        f"et de {fr(mae['v2'][0.25], 2)} à {fr(mae['v2'][1.0], 2)} en v2 ; la seconde moitié des cellules n'apporte que {fr(mae['v1'][0.5] - mae['v1'][1.0], 2)} et {fr(mae['v2'][0.5] - mae['v2'][1.0], 2)} point. "
        f"Le modèle s'appuie d'abord sur les contrôles de la cellule elle-même et n'emprunte aux autres qu'un a priori : il reste utilisable avec peu de cellules.",
        f"**`power_law` est sobre ; l'hybride coûte plus cher pour un gain en domaine seulement.** `power_law` s'entraîne en {fr(f.loc['power_law', 'train_wall_s'], 0)} s avec {fr(f.loc['power_law', 'weights_kb'], 0)} Ko de poids ; "
        f"l'hybride demande {fr(train_ratio, 1)} fois plus de temps d'entraînement, {fr(f.loc['hybrid', 'weights_kb'] / f.loc['power_law', 'weights_kb'], 0)} fois plus de poids, "
        f"{fr(predict_ratio, 1)} fois plus de temps de prédiction (v1) et environ {fr(energy_ratio, 1)} fois plus d'énergie (entraînement + une prédiction v1, borne haute). "
        f"La mémoire ne change pas ({fr(f.loc['power_law', 'predict_v1_peak_ram_mb'], 0)} Mo) : elle vient de Python et de pandas, pas du modèle.",
    ]


def limits(scores: pd.DataFrame, per_cell: pd.DataFrame, machine: dict) -> list[str]:
    worst = per_cell[(per_cell["model"] == "power_law") & (per_cell["split"] == "v1") & (per_cell["domain"] == "e304")].sort_values("mae", ascending=False).iloc[0]
    plugged = machine.get("plugged_in")
    power = "" if plugged is None else (" Mesures prises sur secteur." if plugged else " Mesures prises sur batterie : les temps sont plus lents et moins stables que sur secteur.")
    return [
        f"**Hors domaine, l'erreur réelle peut être bien plus grande que v2.** v2 retire les domaines e304 et d18b de l'entraînement, mais ce ne sont pas les domaines cachés. En laissant un domaine "
        f"entier de côté à tour de rôle (leave-one-domain-out, étude `src/forecast/power_law_v2_report.txt`, 131 cellules), le MAE moyen de `power_law` est de **{fr(LODO_POWER_LAW['mean'], 1)}** points "
        f"(b346 {fr(LODO_POWER_LAW['b346'], 1)}, d18b {fr(LODO_POWER_LAW['d18b'], 1)}, e304 {fr(LODO_POWER_LAW['e304'], 1)}), contre {fr(scores.set_index(['model', 'split']).loc[('power_law', 'v1'), 'official_mae'], 1)} dans le domaine.",
        f"**Peu de cellules hors du grand domaine.** v1 compte 2 cellules e304 et 1 d18b ; une seule cellule ({worst['cell_id'][:11]}…, MAE {fr(worst['mae'], 1)}) pèse à elle seule sur le score e304. "
        f"Les taux par domaine sont des ordres de grandeur, pas des mesures stables.",
        "**Le détecteur de domaine de l'hybride reste imparfait.** Un détecteur alternatif, pré-enregistré (descripteurs de stress), a été rejeté : il envoie 15 cellules v2 sur 16 vers `power_law`, "
        "mais la seule restante suffit à faire perdre l'hybride contre `power_law` sur v2 (4,41 contre 4,29). Voir `src/forecast/ood_stress_report.txt`.",
        "**Le lockbox n'est pas utilisé ici.** Les 15 cellules du lockbox sont hors de tous les calculs de ce document ; le score final est inconnu tant que le run final n'a pas eu lieu. "
        "Les poids officiels de v1 et v2 ont, eux, été ajustés sur des cellules d'entraînement qui contiennent ces 15 cellules (depuis la PR #19) ; la courbe de données les retire de ses ajustements.",
        "**Énergie : estimation, pas mesure.** L'énergie suppose que le processeur consomme son TDP "
        f"({fr(machine.get('tdp_w_assumed', 45.0), 0)} W, puissance de base du {machine.get('cpu', 'processeur')}) pendant l'exécution (borne haute) ou sa part du TDP selon le temps CPU (borne basse). "
        "Ni wattmètre ni compteurs RAPL (Windows)." + power,
        "**Les taux « par prévision » favorisent les longues cellules.** Chaque couple (origine, cible) compte pour un : les cellules longues pèsent plus que dans le score officiel, qui moyenne les cellules.",
    ]


def build_report(results: Path) -> str:
    scores, long = pd.read_csv(results / "official_scores.csv"), pd.read_csv(results / "accuracy_long.csv")
    per_cell, curve = pd.read_csv(results / "per_cell.csv"), pd.read_csv(results / "learning_curve.csv")
    frugal, demo_cells = pd.read_csv(results / "frugality.csv"), pd.read_csv(results / "demo_cells.csv")
    machine = json.loads((results / "frugality_machine.json").read_text(encoding="utf-8"))
    points = takeaways(scores, long, per_cell, curve, frugal)
    demo_lines = [f"- **{r['domain']}** ({r['split']}), cellule `{r['cell_id'][:11]}…`, origine à EFC {r['origin_efc']:.0f} : `power_law` MAE {fr(r['power_law_mae'], 1)} "
                  f"({fr(r['power_law_within5_pct'], 0)} % à ±5 pts), hybride MAE {fr(r['hybrid_mae'], 1)} ({fr(r['hybrid_within5_pct'], 0)} % à ±5 pts), aiguillé vers {r['hybrid_route']}."
                  for _, r in demo_cells.iterrows()]
    parts = [
        "# Prévision de l'état de santé des batteries : matériel de soutenance",
        f"*Généré le {datetime.date.today().isoformat()} par `python -m src.defense.report`. Aucun modèle n'a été modifié. Lots de validation v1 (26 cellules, domaines connus) "
        f"et v2 (16 cellules, domaines absents de l'entraînement). Scoreur officiel `evaluate_future_soh.py` non modifié ; le lockbox n'est utilisé nulle part.*",
        "## À retenir (5 points pour le jury)",
        "\n".join(f"{i}. {line}" for i, line in enumerate(points, 1)),
        "## 1. Chiffres clés",
        "Les trois modèles sont rejoués prévision par prévision avec les poids de `src.forecast.build` (ajustés sans les cellules évaluées). Le rejeu retrouve exactement le score du "
        "scoreur officiel (écart < 1e-6) avant que le moindre taux ne soit calculé. « à ±2 pts » est la part des prévisions dont l'erreur absolue de SoH ne dépasse pas 2 points.",
        key_numbers(scores, long),
        "Par prévision, les cellules longues pèsent plus ; en moyenne par cellule, chaque cellule compte une fois, comme dans le score officiel.",
        "## 2. Précision par domaine et par horizon",
        f"![Précision selon l'horizon]({FIGURES[0]})",
        "Par domaine (MAE par cellule · part des prévisions à ±5 pts, entre parenthèses le nombre de cellules) :",
        domain_table(scores, long),
        "Par horizon, en EFC entre l'origine et la cible (MAE par cellule · part des prévisions à ±5 pts) :",
        horizon_table(long),
        "## 3. Plus de données aident-elles ?",
        f"![Courbe de données]({FIGURES[1]})",
        "`power_law` est entraîné par sa procédure inchangée sur 25, 50, 75 et 100 % des cellules d'entraînement du lot (cellules entières, tirage stratifié par domaine, 3 tirages), "
        "puis noté par le scoreur officiel. Le lockbox est retiré de chaque tirage : le point à 100 % utilise 90 cellules (v1) et 100 cellules (v2), donc diffère un peu du score de la soumission.",
        learning_table(curve),
        "## 4. Frugalité : temps, mémoire, taille, énergie",
        f"Machine : {machine['cpu']}, {machine['physical_cores']} cœurs, {machine['logical_cpus']} threads, {fr(machine['ram_gb'], 0)} Go, {machine['os']}, Python {machine['python']}, sans GPU. "
        "Prédiction : scoreur officiel, médiane de plusieurs passages ; « net du plancher » = temps au-dessus de celui de `mean_rate`, qui ne calcule presque rien et mesure donc le coût du scoreur "
        "lui-même (transport JSON, pandas). RAM : pic du processus de la soumission. Entraînement : procédure du dépôt sur les cellules de v1 sans le lockbox (90 cellules)."
        + ("" if machine.get("plugged_in") is not False else f" **Mesures prises sur batterie ({machine.get('battery_percent')} %) : les temps sont plus lents et moins stables que sur secteur ; "
                                                                "les rapports entre modèles, mesurés dans les mêmes passages, sont plus fiables que les valeurs absolues.**"),
        frugality_tables(frugal, machine),
        f"Hypothèse d'énergie : le processeur consomme son TDP ({fr(machine['tdp_w_assumed'], 0)} W) pendant l'exécution (borne haute) ; la borne basse prend la part du TDP proportionnelle au temps CPU "
        f"divisé par les {machine['logical_cpus']} threads. Ce sont des ordres de grandeur, pas des mesures.",
        "## 5. Démonstration sur trois cellules",
        f"![Prévisions sur trois cellules]({FIGURES[2]})",
        "Une cellule par domaine, la cellule médiane (MAE de `power_law`) du domaine, pour ne pas choisir les plus flatteuses. Les modèles ne voient que l'historique jusqu'à l'origine (30 % de la vie).",
        "\n".join(demo_lines),
        "## 6. Limites honnêtes",
        "\n".join(f"- {line}" for line in limits(scores, per_cell, machine)),
        "## 7. Reproduire",
        "```\npython -m src.forecast.build --data data/raw/daher/train.parquet --kit data/raw/daher/kit --models mean_rate power_law hybrid --splits v1 v2\n"
        "python -m src.defense.accuracy\npython -m src.defense.learning_curve --workers 6\npython -m src.defense.frugality   # machine au repos, sur secteur\n"
        "python -m src.defense.plots\npython -m src.defense.demo\npython -m src.defense.report\n```",
    ]
    return "\n\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results/defence"))
    args = parser.parse_args()
    missing = [name for name in FIGURES if not (args.results / name).exists()]
    if missing:
        raise SystemExit(f"missing figures {missing}: run src.defense.plots and src.defense.demo first")
    text = build_report(args.results)
    (args.results / "defence_report.md").write_text(text, encoding="utf-8")
    print(f"defence_report.md: {len(text.splitlines())} lines in {args.results}")


if __name__ == "__main__":
    main()
