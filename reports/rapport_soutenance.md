# Matériel de soutenance : précision, données, sobriété et démo

Personne 4 · branche `iriange` · code à `dev` 1bb3dcd · scoreur Daher `evaluate_future_soh.py` non modifié (sha256 `edb979b459d3…`).
Aucun modèle n'a été modifié : les scripts de `src/defense/` lisent `src/forecast` et rejouent ses procédures.

## En bref

1. **`power_law` reste le modèle de samedi.** L'hybride avec le vrai détecteur fait mieux sur v1 (3,49 contre 5,12) mais moins bien sur v2 (4,36 contre 4,29). La règle de l'équipe exigeait « au moins aussi bien sur v2 ».
2. **Environ 8 prévisions sur 10 sont à moins de 5 points** de la référence : 79 % (v1) et 89 % (v2) pour `power_law`. Le gain de l'hybride en v1 vient surtout de la bande ±5 (+7 points de pourcentage).
3. **`power_law` profite des données, puis plafonne.** On passe de 5,88 avec 10 cellules à 4,84 avec 100 cellules. Au-delà de 100 cellules, le gain devient négligeable (4,82 avec toutes).
4. **L'hybride coûte environ 6 fois plus d'énergie.** Il faut 3 fois plus de temps pour l'entraîner et 9 fois plus pour prédire.

## 1. Bandes de précision (prédictions officielles)

Protocole : les poids `weights_v1.json` et `weights_v2.json` de `src.forecast.build` ne voient jamais les cellules évaluées. Pour chaque couple (modèle, lot), le scoreur Daher tourne d'abord. Ensuite, `src/defense/bands.py` rejoue la même boucle prédiction par prédiction. Le script s'arrête si le MAE ou le nombre de paires diffère du rapport officiel (tolérance 1e-6). Les quatre scores de l'équipe sont retrouvés exactement.

| Modèle | Lot | MAE officiel | Paires | ±2 pts (paires) | ±5 pts (paires) | ±2 pts (moy. par cellule) | ±5 pts (moy. par cellule) |
|---|---|---|---|---|---|---|---|
| power_law | v1 | 5,1215 | 561 292 | 58,9 % | 79,1 % | 47,9 % | 70,9 % |
| hybride | v1 | 3,4891 | 561 292 | 63,9 % | 86,0 % | 55,9 % | 81,6 % |
| power_law | v2 | 4,2862 | 208 694 | 67,8 % | 89,2 % | 50,8 % | 76,6 % |
| hybride | v2 | 4,3605 | 208 694 | 67,4 % | 88,5 % | 51,0 % | 75,1 % |

Lecture des colonnes :
- « Paires » compte chaque couple (origine, cible). Les longues cellules y pèsent donc plus.
- « Moyenne par cellule » calcule la part dans chaque cellule, puis fait la moyenne entre cellules, comme le score officiel. Elle est plus basse parce que les cellules courtes, avec peu de contrôles, sont plus difficiles.

Par domaine, en ±5 points (paires) :

| | b346 | d18b | e304 |
|---|---|---|---|
| power_law v1 | 82,6 % | 72,2 % | 60,4 % |
| hybride v1 | 87,4 % | 70,3 % | 79,0 % |
| power_law v2 | – | 79,1 % | 91,1 % |
| hybride v2 | – | 78,7 % | 90,3 % |

**Pourquoi l'hybride perd en v2 : l'aiguillage du vrai détecteur.** On regarde la décision finale par cellule (`data/routes.csv`) :
- En v1, 25 cellules sur 26 vont vers `residual_ml`, ce qui est le comportement attendu dans le domaine.
- En v2, 12 cellules hors domaine sur 16 vont vers `power_law`, mais **4 vont à tort vers `residual_ml`** (2 d18b, 2 e304).

Ces 4 erreurs d'aiguillage suffisent à faire passer v2 de 4,29 (oracle) à 4,36.

Figure : `fig1_bandes_precision.png`.

## 2. Courbe de données de `power_law`

Protocole (`src/defense/data_curve.py`) :
- On reprend les 15 plis de validation croisée de `src.forecast.cv` : 5 plis × 3 graines, cellules entières, stratifiés par domaine.
- Dans chaque pli, les cellules évaluées ne changent jamais. Seules les cellules d'entraînement sont sous-échantillonnées, avec 10, 25, 50, 100 ou toutes. Le tirage est stratifié par domaine, avec une graine fixe.
- `power_law` est entraîné par sa procédure inchangée, `fitting.tune_power_law`.
- Le score vient du rejeu de la boucle Daher (`src.forecast.protocol`). `src.forecast.cv` vérifie déjà que ce rejeu est identique au scoreur officiel.

| Cellules d'entraînement | MAE moyen | Écart-type (15 plis) | Cellules dans la table a priori* | Temps d'entraînement moyen |
|---|---|---|---|---|
| 10 | 5,88 | 1,20 | 6 à 10 | 18 s |
| 25 | 5,34 | 0,77 | 17 à 23 | 45 s |
| 50 | 5,11 | 0,72 | 35 à 43 | 96 s |
| 100 | 4,84 | 0,96 | 76 à 81 | 180 s |
| toutes (~105) | **4,8189** | 0,97 | 76 à 85 | 188 s |

\* Seules les cellules avec au moins 5 contrôles entrent dans la table a priori de `power_law`.

**Test de non-régression :** avec toutes les cellules, on retrouve exactement **4,8189**, le chiffre de `power_law_v2_report.txt` obtenu avec le scoreur officiel. Le protocole est donc bien celui de l'équipe.

**Lecture :**
- Diviser les données par 10 coûte environ 1 point de MAE (+22 %).
- De 100 cellules à toutes, le gain n'est plus que de 0,02 point.
- L'écart entre plis (environ 1 point) est plus grand que l'écart entre 50 et 105 cellules. Le choix des cellules testées compte plus que la quantité de données au-delà de 50 cellules.

**Argument pour la soutenance :** `power_law` reste utilisable avec peu de cellules. C'est logique, car le modèle s'appuie d'abord sur les contrôles de la cellule elle-même et n'emprunte aux autres cellules qu'un a priori.

Figure : `fig2_courbe_donnees.png`.

## 3. Sobriété : temps, CPU, énergie

Protocole (`src/defense/sobriety.py`), sur la même machine (Intel i5-12450H, 8 cœurs et 12 threads, 16 Go, Windows, sans GPU) et avec un processeur inactif par ailleurs :
- **Entraînement :** la procédure du dépôt (`build.train_split`) sur les 105 cellules d'entraînement de v1.
- **Prédiction :** la boucle Daher sur les 26 cellules de v1, en moyenne sur 3 répétitions.

| Modèle | Étape | Temps réel | Temps CPU | Utilisation CPU | Énergie, TDP × temps CPU | Énergie, CodeCarbon | CO₂, CodeCarbon |
|---|---|---|---|---|---|---|---|
| power_law | entraînement | 96 s | 93 s | 0,97 cœur | 0,10 Wh | 1,23 Wh | 0,05 g |
| power_law | prédiction | 12 s | 12 s | 0,98 cœur | 0,012 Wh | 0,15 Wh | 0,006 g |
| hybride | entraînement | 298 s | 545 s | 1,83 cœur | 0,57 Wh | 3,91 Wh | 0,16 g |
| hybride | prédiction | 108 s | 106 s | 0,98 cœur | 0,11 Wh | 1,26 Wh | 0,05 g |

**Rapport hybride / power_law :** ×3,1 en temps d'entraînement, ×8,9 en temps de prédiction, et environ ×6 en énergie totale avec les deux estimations.

Précautions :
- Les deux estimations d'énergie sont des **ordres de grandeur**, pas des mesures au wattmètre.
- Sous Windows, CodeCarbon n'a pas accès aux compteurs RAPL. Il estime alors la puissance du CPU à partir du TDP et de l'utilisation, et ajoute la RAM. C'est pour cela qu'il donne environ 10 fois plus que l'estimation « 45 W × part des 12 threads ».
- Le **classement** des modèles et les **rapports** entre eux sont les mêmes avec les deux méthodes.
- Les temps de prédiction sont plus longs que ceux de `domain_transfer.txt` (5,3 s pour `power_law` en v1), qui ont été mesurés sur une autre machine avec le worker officiel. Comparer uniquement des chiffres pris sur la même machine.
- La branche `moussa` contient un `residual_ml` 5 à 7 fois plus rapide, non fusionné. Il réduirait le coût de prédiction de l'hybride. Cette version n'a pas été mesurée ici.

Figure : `fig3_sobriete.png`. À gauche, les temps. À droite, la précision en fonction de l'énergie.

## 4. Démo sur une cellule réelle

Notebook `demo_prevision_soh.ipynb`, exécuté et enregistré avec ses sorties. Il choisit dans v1 la cellule b346 qui a le plus de contrôles (`cell_0089…e50e2b` : 2 900 lignes, 29 contrôles), donc une cellule jamais vue par les poids `weights_v1.json`. Il coupe l'historique au quart de la vie de la cellule (EFC 721), puis prédit le SoH aux EFC suivants.

| | MAE sur cette cellule | ±2 pts | ±5 pts |
|---|---|---|---|
| power_law | 5,79 | 39 % | 74 % |
| hybride (aiguillé vers residual_ml) | 5,38 | 43 % | 74 % |

Ce que montre la figure (`fig4_demo_cellule.png`) :
- Les deux modèles suivent bien les contrôles futurs pendant environ 1 500 EFC.
- Aucun des deux ne prévoit la **chute brutale** (le « genou ») après l'EFC 2 250. Rien dans l'historique connu à l'EFC 721 ne l'annonce.

C'est la principale limite à présenter honnêtement. `power_law_v2_report.txt` identifie aussi les cellules à genou et les origines avec moins de 5 contrôles comme les principales sources d'erreur.

## Reproduire

Depuis la racine du dépôt, avec l'environnement de `configs/HOWTO.txt`, le kit dans `data/raw/daher/kit/` et `train.parquet` dans `data/raw/daher/` :

```
python -m src.forecast.validation --data data/raw/daher/train.parquet --schema data/raw/daher/kit/schema.json --out data/valid
python -m src.forecast.build --data data/raw/daher/train.parquet --kit data/raw/daher/kit --models power_law hybrid --splits v1 v2   (~11 min)
python -m src.defense.bands                       (bandes, vérifiées contre le scoreur officiel)
python -m src.defense.data_curve --workers 8      (75 entraînements, ~18 min avec 8 processus)
python -m src.defense.sobriety                    (~13 min, à lancer sur une machine au repos)
python -m src.defense.figures                     (les 3 figures dans reports/)
```

Pour la démo, ouvrir `reports/demo_prevision_soh.ipynb` et tout exécuter. Les tableaux bruts sont dans `reports/data/`.

## Limites

- v1 et v2 sont petits : 26 et 16 cellules, dont 2 cellules e304 en v1. Un seul tirage de cellules suffit à déplacer un score par domaine de plusieurs points.
- La courbe de données utilise la validation croisée et non v1/v2, pour avoir 15 points par taille. Son MAE (4,82) n'est donc pas comparable directement à v1 (5,12) ou v2 (4,29).
- Les énergies sont des estimations CPU, sans GPU ni wattmètre.
