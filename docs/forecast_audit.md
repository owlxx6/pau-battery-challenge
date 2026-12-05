# Audit des prévisions de SoH · phases 1 à 3.5

Le modèle hybride gagne 1,1414 point en validation croisée. En moyenne sur les trois domaines laissés de côté, son erreur augmente de 0,0309 point par rapport à la loi de puissance. Sur b346, les 16 cellules d’entraînement conduisent à un coefficient résiduel nul et les deux prévisions coïncident. Sur les 16 autres cellules, aucun indicateur observable ne sépare les gagnants de manière stable entre CV et LODO.

## Références et environnement

Comparaison de main `c3258b8`, de dev `710bc51` et de la branche taha issue de dev après corrections. Les répertoires de soumission ont été reconstruits à part, avec les poids d’archive. Le code de soumission reconstruit sur main correspond au code publié. L’archive v1 utilise 105 cellules d’entraînement et 26 de validation. L’archive v2 en utilise 115 et 16. Les ensembles de validation historiques sont disjoints des 15 cellules réservées. Les poids d’archive sont antérieurs à cette réserve. Les nouvelles études utilisent 116 cellules, dont 100 b346, 6 d18b et 10 e304. Aucun score de lockbox.

La PR #19 change ainsi la population disponible pour les nouvelles études. La référence historique communiquée pour la loi de puissance était de 4,71 ± 0,70 en CV et de 8,59 en LODO. Les écarts ci-dessous se rapportent aux modèles réentraînés sur les mêmes plis de 116 cellules.

Sous CPython 3.11.9, les trois révisions passent chacune les huit exécutions de server_check. Le worker isolé installe NumPy 2.4.6 et pandas 3.1.1 pour le kit. Les MAE proviennent uniquement des poids propres au split. Les poids globaux servent au contrôle de finitude. Les 24 contrôles exigés sous CPython 3.13.9 restent en attente d’un interpréteur accessible. Le Python 3.13 installé sur le poste est 3.13.17.

## Score officiel et ressources sous Python 3.11.9

Le kit calcule une MAE par cellule, puis la moyenne entre cellules. v1 contient 561 292 paires, v2 en contient 208 694. L’ordre des trois colonnes de temps et de RAM est main, dev initial, taha corrigée. Le pic mémoire est le maximum du working set du processus worker observé à intervalles de 70 ms. Les temps proviennent d’un seul passage par configuration avec charge concurrente variable.

| Modèle | Split | MAE commune | b346 | d18b | e304 | s main | s dev | s taha | Mio main | Mio dev | Mio taha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| power_law | v1 | 5.1215 | 4.5244 | 4.2947 | 12.4011 | 10.23 | 8.44 | 9.65 | 116.1 | 111.0 | 115.8 |
| power_law | v2 | 4.2862 | — | 3.9745 | 4.4732 | 4.32 | 3.80 | 3.27 | 103.6 | 103.5 | 103.9 |
| hybrid | v1 | 3.4891 | 2.7724 | 4.1221 | 11.4141 | 71.94 | 21.28 | 15.34 | 115.9 | 115.7 | 115.5 |
| hybrid | v2 | 4.3605 | — | 3.8916 | 4.6418 | 13.23 | 5.27 | 3.93 | 103.7 | 103.9 | 103.9 |

Les tests complets donnent 100 réussites sur main, 174 sur dev initial et 183 sur taha, avec 593 sous-tests sur taha. Les cinq avertissements du dernier passage proviennent des chemins de repli du détecteur exercés par les tests.

La comparaison du vecteur float64 sur chaque origine et chaque cible du kit donne zéro bit différent entre les trois révisions, sur les deux modèles et les deux splits. Les réentraînements indépendants des phases 1 et 3 donnent les mêmes poids, les mêmes empreintes de prévisions et les mêmes scores sur chacun des 18 plis pour les deux modèles.

## Audit de code

| Sévérité | Constat dans le chemin audité | Correction ou portée |
| --- | --- | --- |
| HIGH | CV et LODO pouvaient inclure les cellules réservées et réutiliser un résultat calculé sur un autre pli. | Exclusion par identifiant avant partition, vérification des cellules du parquet et de la provenance des résultats en cache. |
| HIGH | Le nom du dossier protégeait la lockbox. Un parquet déplacé, mélangé ou renommé pouvait atteindre le scorer. | Contrôle des identifiants avant score officiel, replay et mesure de ressources. Tests sur identifiants synthétiques. |
| HIGH | Le scorer pouvait employer les poids toutes cellules lorsqu’un fichier de poids de validation manquait. | Erreur explicite avant tout calcul pour les candidats entraînés. |
| HIGH | L’ancienne étude de stress pouvait exclure la réserve du détecteur tout en la conservant dans l’ajustement des autres composants. | Apprentissage de tous les composants de l’étude sur les seules cellules autorisées. |
| MEDIUM | Un check-up répété de part et d’autre d’une lacune pouvait être compté deux fois. | Déduplication par rapport au dernier check-up valide, y compris pour un historique fourni en plusieurs appels. |
| MEDIUM | Un premier appel direct tardif pouvait figer une autre décision de routage qu’une séquence au pas de huit. | Le détecteur utilise le même préfixe causal de 33 lignes dans les deux modes. |
| MEDIUM | La conversion numérique du tableau complet pouvait lire la valeur d’une colonne privée. | Sélection des entrées publiques avant conversion en présence d’une colonne privée. Test avec des objets dont la conversion lève une exception. |
| MEDIUM | Une défaillance du détecteur activait la loi de puissance sans avertissement du worker. | Avertissement testé avec la cause et conservation de la prévision de repli. |
| LOW | Deux fonctions d’entraînement du détecteur de stress entraient dans le paquet d’inférence. | Retrait lors de l’assemblage, dans un commit distinct. |
| LOW | La génération historique de figures dépend d’artefacts antérieurs. Le replay de défense est une vue distincte du scorer. L’énergie publiée est estimée. | Les MAE de cet audit viennent du kit et les mesures de mémoire du processus worker. |

Le périmètre couvre les 30 fichiers de `git diff --name-only c3258b8..710bc51`.

**Manifestes et protocole de découpage** · `HOWTO.txt`, `validation_cells/lockbox.json`, `validation_cells/smoke.json`.

**Défense, calcul des agrégats, mesures, graphiques et tests** · `__init__.py`, `accuracy.py`, `demo.py`, `figures.py`, `frugality.py`, `learning_curve.py`, `pairs.py`, `plots.py`, `records.py`, `report.py`, `test_defence.py`.

**Construction, modèles, inférence, stress, validation et tests** · `build.py`, `candidates/hybrid.py`, `candidates/power_law.py`, `candidates/residual_ml.py`, `common.py`, `ood_stress.py`, `ood_stress_eval.py`, `ood_stress_preregistration.txt`, `ood_stress_report.txt`, `score.py`, `test_forecast.py`, `test_inference_paths.py`, `test_ood_stress.py`, `test_package.py`, `test_validation_sets.py`, `validation.py`.

Les tests des paquets autonomes exercent le démarrage sans CU avec les deux champs NaN, le retard négatif, l’origine à une ligne, les cibles désordonnées ou dupliquées et les horizons supérieurs à 5 000 EFC. Ils contrôlent la finitude, les bornes, la monotonie selon l’EFC, la restitution dans l’ordre demandé, l’isolation des modèles par cellule et la parité entre appels directs et incrémentaux. L’assemblage conserve trois fichiers et une dépendance d’inférence, NumPy.

## Validation hors pli

Les plis de CV sont constitués de cellules entières, cinq plis pour chacune des graines 0, 1 et 2. L’écart-type porte sur les 15 MAE de pli. Le LODO accorde un tiers de poids à chacun des trois domaines. Le recalcul indépendant donne les valeurs suivantes.

| Protocole | power_law | hybrid |
| --- | --- | --- |
| CV | 4,7886 ± 0,6787 | 3,6472 ± 0,4582 |
| LODO macro-domaine | 8,6594 | 8,6902 |

### Diagnostic par nombre de CU, horizon, domaine et forme

Dans chaque classe, on moyenne les erreurs des paires par cellule et par pli, puis les graines par cellule, puis les cellules de la classe. Les 100 cellules b346 pèsent donc davantage dans les classes regroupant les domaines. La forme est une annotation rétrospective de la courbe complète, réservée à l’analyse. En dessous de 8 CU ou 100 lignes, la cellule reste non classée.

| CU observés | Cellules | CV PL | CV hybride | LODO PL | LODO hybride |
| --- | --- | --- | --- | --- | --- |
| 1 | 116 | 6.278 | 5.139 | 11.626 | 11.662 |
| 2 | 115 | 4.841 | 3.589 | 12.445 | 12.450 |
| 3 | 103 | 3.637 | 3.357 | 12.480 | 12.515 |
| 4 | 97 | 3.751 | 3.186 | 12.747 | 12.787 |
| 5+ | 84 | 4.076 | 3.476 | 10.799 | 10.795 |

| Horizon (EFC) | Cellules | CV PL | CV hybride | LODO PL | LODO hybride |
| --- | --- | --- | --- | --- | --- |
| ≤ 50 | 116 | 2.382 | 1.787 | 3.416 | 3.434 |
| ]50, 200] | 115 | 4.292 | 3.228 | 6.858 | 6.880 |
| ]200, 500] | 102 | 4.379 | 3.769 | 9.953 | 9.948 |
| > 500 | 83 | 5.166 | 4.771 | 17.040 | 17.051 |

| Domaine | Cellules | CV PL | CV hybride | LODO PL | LODO hybride |
| --- | --- | --- | --- | --- | --- |
| b346 | 100 | 4.758 | 3.437 | 11.884 | 11.884 |
| d18b | 6 | 4.618 | 4.385 | 8.646 | 8.609 |
| e304 | 10 | 5.180 | 5.281 | 5.448 | 5.578 |

| Forme | Cellules | CV PL | CV hybride | LODO PL | LODO hybride |
| --- | --- | --- | --- | --- | --- |
| départ rapide | 21 | 2.426 | 2.336 | 12.267 | 12.366 |
| coude | 28 | 4.235 | 3.733 | 11.401 | 11.388 |
| coude et départ rapide | 21 | 3.018 | 2.579 | 16.024 | 16.024 |
| quasi linéaire | 4 | 7.705 | 7.591 | 7.644 | 7.486 |
| non classée | 42 | 6.942 | 4.398 | 8.353 | 8.353 |

| Domaine | Forme | Cellules | CV PL | CV hybride | LODO PL | LODO hybride |
| --- | --- | --- | --- | --- | --- | --- |
| b346 | départ rapide | 14 | 1.612 | 1.476 | 15.867 | 15.867 |
| b346 | coude | 23 | 4.272 | 3.658 | 12.127 | 12.127 |
| b346 | coude et départ rapide | 21 | 3.018 | 2.579 | 16.024 | 16.024 |
| b346 | non classée | 42 | 6.942 | 4.398 | 8.353 | 8.353 |
| d18b | départ rapide | 1 | 7.388 | 5.936 | 11.569 | 11.717 |
| d18b | coude | 5 | 4.064 | 4.074 | 8.061 | 7.987 |
| e304 | départ rapide | 6 | 3.496 | 3.741 | 3.984 | 4.306 |
| e304 | quasi linéaire | 4 | 7.705 | 7.591 | 7.644 | 7.486 |

### Stress hors de la plage d’entraînement de la ridge

Les bornes viennent des préfixes des seules cellules éligibles de l’entraînement de chaque pli. L’excès est la distance à la borne franchie, divisée par l’écart-type d’entraînement pondéré par cellule. Le P95 porte sur toutes les origines valides, y compris les excès nuls. La dernière colonne mesure la fraction des origines qui déclencheraient le clip existant à trois écarts-types. Ce diagnostic ne réentraîne aucune variante de H1.

| Domaine | Stress | Origines | Hors plage (%) | Cellules hors plage | P95 (σ) | Max (σ) | Au-delà de 3σ (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| b346 | T | 14031 | 12.63 | 21 | 0.376 | 0.438 | 0.00 |
| b346 | hot | 14031 | 17.38 | 11 | 0.776 | 1.130 | 6.21 |
| b346 | high_soc | 14031 | 0.00 | 0 | 0.000 | 0.000 | 0.00 |
| b346 | high_c_rate | 14031 | 22.88 | 28 | 0.004 | 0.004 | 0.00 |
| d18b | T | 622 | 0.00 | 0 | 0.000 | 0.000 | 0.00 |
| d18b | hot | 622 | 0.00 | 0 | 0.000 | 0.000 | 0.00 |
| d18b | high_soc | 622 | 15.27 | 1 | 0.523 | 0.710 | 17.36 |
| d18b | high_c_rate | 622 | 0.00 | 0 | 0.000 | 0.000 | 0.00 |
| e304 | T | 1605 | 69.84 | 7 | 0.584 | 0.838 | 0.00 |
| e304 | hot | 1605 | 0.00 | 0 | 0.000 | 0.000 | 0.00 |
| e304 | high_soc | 1605 | 61.12 | 6 | 0.413 | 0.453 | 0.00 |
| e304 | high_c_rate | 1605 | 24.74 | 3 | 0.754 | 0.821 | 0.00 |

### Variables observables pour le routage H2

Le gagnant est déterminé sur l’erreur moyenne de chaque cellule. Les égalités à 1e-9 point près sont exclues de l’AUC. Les variables sont calculées sur le préfixe ou les cibles demandées et agrégées par cellule en pondérant les origines par leur nombre de cibles. La distance est normalisée par le seuil du détecteur du pli. L’instabilité est la variation absolue de l’exposant ajusté depuis l’origine précédente. Une AUC supérieure à 0,5 associe une valeur élevée à une victoire de la loi de puissance.

| Population | Variable | AUC CV | AUC LODO | ρ CV avec MAE hybride − PL | ρ LODO |
| --- | --- | --- | --- | --- | --- |
| ALL | d_ood | 0.516 | 0.587 | 0.153 | 0.109 |
| ALL | n_cu | 0.464 | 0.746 | 0.265 | 0.135 |
| ALL | horizon | 0.507 | 0.762 | 0.281 | 0.112 |
| ALL | instability | 0.597 | 0.365 | -0.167 | -0.072 |
| b346 | d_ood | 0.417 | — | 0.079 | — |
| b346 | n_cu | 0.463 | — | 0.324 | — |
| b346 | horizon | 0.512 | — | 0.348 | — |
| b346 | instability | 0.575 | — | -0.259 | — |
| d18b | d_ood | 0.889 | 1.000 | 0.657 | 1.000 |
| d18b | n_cu | 0.667 | 0.778 | -0.143 | 0.429 |
| d18b | horizon | 0.667 | 0.778 | -0.143 | 0.429 |
| d18b | instability | 0.222 | 0.111 | -0.371 | -0.829 |
| e304 | d_ood | 0.292 | 0.375 | -0.527 | -0.479 |
| e304 | n_cu | 0.375 | 0.875 | -0.224 | 0.406 |
| e304 | horizon | 0.500 | 0.792 | -0.030 | 0.333 |
| e304 | instability | 0.792 | 0.542 | 0.103 | 0.176 |

La loi de puissance gagne sur 27 cellules en CV contre 89 pour l’hybride. En LODO elle gagne sur 9 cellules, l’hybride sur 7 et les 100 cellules b346 sont à égalité. L’horizon et le nombre de CU séparent partiellement les gagnants LODO, mais le signal disparaît en CV. La distance OOD varie en sens opposé entre d18b et e304. Ces résultats ne valident aucune variable pour fixer le poids du résidu. La PR #24 avait déjà expliqué la MAE v2 de 4,4115 par une cellule e304 au stress familier conservée sur residual_ml (+0,150). Ses oracles historiques sont 3,957 par cellule et 4,2613 par domaine. Aucun de ces résultats officiels n’entre dans les tableaux hors pli.

### Diagnostic aux origines de prévision

Le seuil du détecteur provient de l’entraînement de chaque pli. Une cellule peut contribuer à plusieurs lignes, car le stress évolue avec son historique. La distance est recalculée à chaque origine pour ce diagnostic. Le modèle hybride historique fige sa décision après les 33 premières lignes.

| Classe d’origines | Cellules CV | CV PL | CV hybride | Cellules LODO | LODO PL | LODO hybride |
| --- | --- | --- | --- | --- | --- | --- |
| <33 lignes | 116 | 6.126 | 5.030 | 116 | 11.792 | 11.919 |
| au-delà du seuil | 11 | 7.321 | 7.244 | 26 | 12.718 | 12.709 |
| dans le seuil | 113 | 4.790 | 3.445 | 93 | 10.699 | 10.687 |
| exposant identique | 3 | 14.218 | 13.199 | 6 | 9.654 | 9.560 |
| exposant modifié | 116 | 4.793 | 3.574 | 116 | 11.160 | 11.196 |
| sans précédent | 116 | 9.077 | 8.104 | 116 | 10.148 | 10.193 |

Au-delà du seuil appris, l’hybride gagne 0,077 point en CV et 0,009 en LODO. Ces écarts portent respectivement sur 11 et 26 cellules. Ils ne justifient pas de choisir le poids du résidu à partir de cette seule distance.

### Détail des scores et ressources par pli

Les temps viennent du scorer de référence lors du premier passage. La mémoire a été relevée sur un passage supplémentaire du worker corrigé, avec contrôle d’égalité de chaque MAE.

| Pli | Entraînement | Validation | Paires | MAE PL | MAE hybride | s PL | s hybride | Mio PL | Mio hybride |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lodo_b346 | 16 | 100 | 1669562 | 11.8840 | 11.8840 | 21.08 | 50.84 | 161.4 | 161.6 |
| lodo_d18b | 110 | 6 | 33402 | 8.6461 | 8.6087 | 0.78 | 1.07 | 95.9 | 95.5 |
| lodo_e304 | 106 | 10 | 175292 | 5.4480 | 5.5780 | 2.12 | 2.22 | 91.7 | 103.0 |
| cv_s0_f0 | 92 | 24 | 709342 | 5.6758 | 3.8688 | 9.35 | 17.47 | 116.9 | 116.8 |
| cv_s0_f1 | 93 | 23 | 397950 | 3.7533 | 3.1170 | 7.49 | 12.23 | 98.4 | 112.4 |
| cv_s0_f2 | 93 | 23 | 200480 | 5.0257 | 4.1964 | 4.03 | 6.90 | 104.5 | 104.4 |
| cv_s0_f3 | 93 | 23 | 292074 | 5.1096 | 4.0583 | 6.34 | 9.99 | 108.1 | 108.2 |
| cv_s0_f4 | 93 | 23 | 278410 | 4.4219 | 3.3868 | 6.62 | 9.81 | 108.3 | 108.7 |
| cv_s1_f0 | 92 | 24 | 260252 | 4.0039 | 3.0602 | 7.96 | 11.07 | 85.0 | 108.6 |
| cv_s1_f1 | 93 | 23 | 501433 | 4.8779 | 3.5106 | 5.51 | 11.45 | 113.9 | 113.8 |
| cv_s1_f2 | 93 | 23 | 381201 | 4.1555 | 3.3544 | 4.48 | 8.12 | 111.7 | 111.8 |
| cv_s1_f3 | 93 | 23 | 295488 | 4.8797 | 3.6339 | 3.65 | 6.50 | 85.8 | 107.4 |
| cv_s1_f4 | 93 | 23 | 439882 | 5.7980 | 4.3667 | 5.26 | 11.21 | 85.1 | 112.2 |
| cv_s2_f0 | 92 | 24 | 323610 | 4.0959 | 3.1961 | 4.66 | 9.01 | 111.8 | 112.0 |
| cv_s2_f1 | 93 | 23 | 445792 | 5.2812 | 3.4234 | 5.22 | 10.58 | 113.5 | 112.9 |
| cv_s2_f2 | 93 | 23 | 505237 | 4.3408 | 3.1471 | 5.81 | 11.14 | 85.4 | 114.0 |
| cv_s2_f3 | 93 | 23 | 423692 | 4.5062 | 4.2318 | 4.38 | 7.72 | 112.3 | 87.0 |
| cv_s2_f4 | 93 | 23 | 179925 | 5.9032 | 4.1559 | 2.12 | 3.43 | 83.9 | 102.8 |

Arrêt au diagnostic de phase 3.5. Le passage au préenregistrement de la phase 4 nécessite l’accord du responsable.
