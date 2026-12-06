# Prévoir la santé d'une batterie (défi IA Pau × Daher)

**Le problème.** Une batterie perd de la capacité en vieillissant : son état de santé (SoH, en %) part de 100 % et baisse avec les cycles d'usage (EFC).
**Ce qu'on prédit.** À partir de l'historique connu d'une cellule (27 colonnes de mesures), on prévoit son SoH à n'importe quel EFC futur.
**Comment on est noté.** Erreur moyenne en points de SoH, calculée par le script des organisateurs (`evaluate_future_soh.py`) sur des cellules jamais vues.

## Le modèle soumis : A = power_law + a priori KIT

- **Courbe d'usure :** SoH(e) = 100 − b · e^c, ajustée par estimation bayésienne sur les contrôles de capacité de la cellule.
- **A priori :** les paramètres (log b, c) viennent des cellules d'entraînement qui ont le même profil de stress (8 descripteurs, noyau gaussien). Le modèle A compte 249 cellules de référence : 102 cellules Daher et 147 cellules publiques du KIT.
- **Prévision :** ancrée sur le dernier check-up, jamais croissante, bornée à [0 ; 100]. 11 colonnes sur 27 sont lues.
- **Livraison :** 3 fichiers (`submission.py`, `requirements.txt`, `weights.json`), numpy seul. Dossier : `submissions_candidates/power_law_kit_A_final/`, `weights.json` sha256 `b8131858…`, tag `v1.2-power-law-kit`.
- La version précédente (v1.1, sans KIT) est dans `submissions_final/power_law/` (tag `v1.1-power-law`).

| Mesure (points de SoH, plus bas = mieux) | v1.1 (sans KIT) | **A (avec KIT)** |
|---|---:|---:|
| Jeu de validation v1 | 5,12 | **5,06** |
| Jeu de validation v2 | 4,29 | **4,24** |
| Lockbox (15 cellules, un seul passage) | 5,26 | **5,07** |
| Validation croisée (15 plis) | 4,79 | **4,66** |
| Domaine inconnu (LODO, 3 domaines) | 8,66 | **5,77** |
| Jeu caché des organisateurs | n/d | **3,59** (score communiqué par les organisateurs) |

Chiffres reproductibles dans `results/kit_prior/summary.csv`, `results/defence/official_scores.csv` et `results/lockbox_final/report.md`. L'étude est pré-enregistrée (`docs/prereg_kit_prior.md`). Les pistes explorées sont gardées : `hybrid` et `residual_ml` (`src/forecast/candidates/`), `power_law_v2` (étude négative, `src/forecast/power_law_v2_report.txt`).

## Installer

Python 3.11 ou plus.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt     (Windows)
.venv/bin/python -m pip install -r requirements.txt         (macOS / Linux)
```

Seuls `src/`, `app/`, `configs/` et `requirements.txt` sont suivis (plus quelques fichiers de résultats listés ci-dessus). Les données et les résultats restent en local : voir `configs/HOWTO.txt` pour les lignes à ajouter à `.git/info/exclude` après un clone. Les données Daher se placent dans `data/raw/daher/` (jamais dans git). Les commandes de `configs/HOWTO.txt` qui citent `src.run` concernent le prototype NASA archivé.

## Lancer l'application de démonstration

```
.venv\Scripts\python -m streamlit run app/daher_app.py
```

Cinq pages : accueil, prévision interactive, scores, sécurité, sobriété. La page « Prévision interactive » a besoin de `data/valid/` (jeux v1 et v2, en local). L'ancienne application du prototype NASA est archivée (`archive/nasa_prototype/app.py`).

## Lancer les tests

```
.venv\Scripts\python -m pytest src -q
```

## Reconstruire la soumission

1. Les 3 fichiers se régénèrent à l'identique à partir de `weights.json` :

   ```python
   import json
   from pathlib import Path
   from src.forecast import package
   weights = json.loads(Path("submissions_candidates/power_law_kit_A_final/weights.json").read_text(encoding="utf-8"))
   package.assemble_folder("power_law", Path("ma_soumission"), weights)
   ```

2. Contrôle serveur strict (venv neuve sous Python 3.13, script des organisateurs inchangé) :

   ```
   python -m src.forecast.server_check submissions_candidates/power_law_kit_A_final ^
       --validation-weights submissions_candidates/power_law_kit_A_final_validation --python <python3.13> --reference <scores.csv>
   ```

   Attendu : v1 5,0564 et v2 4,2406 (`results/kit_prior/official_scores_kit_A.csv`).
3. Estimer de nouveaux poids : `src.forecast.fitting` (cellules Daher) puis `src.forecast.kit_prior` (lignes KIT, config A). La procédure est décrite dans `docs/prereg_kit_prior.md`.

## Plan du dépôt

| Dossier | Contenu |
|---|---|
| `src/forecast/` | Modèle `power_law`, a priori KIT (`kit_prior.py`), validation croisée (`cv.py`), packaging (`package.py`), contrôle serveur (`server_check.py`), pistes `hybrid` / `residual_ml`, tests |
| `src/defense/` | Courbes d'apprentissage, précision par horizon, sobriété, `documentation.py` (génère `documentation.pdf`) |
| `src/` (racine) | Extensions du banc d'essai encore testées : `features.py`, `models.py`, `plugins/`, `adapters/`, `daher_eda.py` |
| `app/` | `daher_app.py` (démo, Streamlit) |
| `configs/` | Gabarits de configuration, `HOWTO.txt`, listes de cellules de validation |
| `docs/` | Pré-enregistrement du prior KIT, audit des prévisions |
| `results/` | Quelques tableaux de résultats suivis (scores, biais, rapport lockbox) |
| `submissions_final/`, `submissions_candidates/` | Dossiers de soumission (v1.1 et A) |
| `archive/` | **archive/ = premier prototype NASA, non utilisé par le modèle soumis** (`archive/nasa_prototype/` : `run.py`, `cascade.py`, `curve.py`, `eda.py`, ancienne application… et leurs tests), plus deux anciens scripts de défense (`figures.py`, `pairs.py`). Pytest ne les collecte pas. |

## Données publiques et crédit

Le modèle A utilise des mesures publiques de **cellules NMC du KIT** (Karlsruhe) : Luh, M. et Blank, T. (2024), KITopen, DOI [10.35097/1969](https://doi.org/10.35097/1969), licence **CC BY 4.0**. Nous avons calculé, à partir de ces mesures, une table de 147 cellules (descripteurs de stress et paramètres de la courbe d'usure) ajoutée à l'a priori. Les données brutes du KIT ne sont pas redistribuées dans ce dépôt.
