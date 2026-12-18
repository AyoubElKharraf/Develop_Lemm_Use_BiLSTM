# 3. Expérimentations et Résultats

## 3.1 Protocole Expérimental et Hyperparamètres

L'entraînement a été réalisé sur **Dataset A (`UD_Arabic-PADT`)** (`6 075` phrases d'entraînement, `909` phrases de validation `dev.jsonl`), sur CPU avec les hyperparamètres définis dans `config.yaml` :

* **Optimiseur :** Adam (`lr = 0.001`), *gradient clipping* (`max_norm = 1.0`).
* **Fonction de perte :** `nn.CrossEntropyLoss(ignore_index=0)`.
* **Batch size & longueur :** `batch_size = 32`, troncature/padding à `max_seq_len = 57`, `seed = 42`.
* **Convergence :** sur `10` époques, le meilleur checkpoint a été sélectionné à l'**époque 3** avec une exactitude de validation de **`90,14 %`** (`train_acc = 97,69 %`, `train_loss = 0,0634`), puis figé dans `checkpoints/bilstm_filtered.pt`.

> `[À COMPLÉTER AVEC LE BINÔME — Indiquer si Samir a obtenu exactement les mêmes courbes/temps sur sa machine ou s'il souhaite ajouter un graphique de loss/accuracy par époque.]`

---

## 3.2 Métriques Évaluées

L'évaluation (`src/engine/evaluate.py`) mesure cinq indicateurs complémentaires, exportés dans `reports/eval_summary.json` :

1. **Exactitude stricte (`accuracy`, %) :** correspondance exacte entre le lemme vocalisé prédit et le lemme cible.
2. **Exactitude normalisée (`normalized_accuracy`, %) :** correspondance après suppression du *tashkeel* (`remove_tashkeel`), permettant d'isoler les écarts purement diacritiques (ex. *sukun* ou voyelle finale).
3. **Exactitude sur mots ambigus (`ambiguous_accuracy`, %) :** exactitude restreinte aux mots possédant strictement plus d'un candidat dans $L_{mor}$.
4. **Taux de fallback OOV (`fallback_rate`, %) :** proportion de tokens absents de $L_{mor}$ (après résolution clitique) ayant déclenché le repli anti-`NaN`.
5. **Débit d'inférence (`tokens_per_sec`, mots/s) :** vitesse de traitement mesurée sur CPU.

---

## 3.3 Synthèse des Résultats Multi-Corpus (`reports/eval_summary.json`)

| Jeu de test | Phrases | Tokens évalués | Exactitude stricte (%) | Exactitude normalisée (%) | Exact. mots ambigus (%) | Fallback OOV (%) | Débit (mots/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UD_Arabic-PADT (`test.jsonl`)** | 680 | 23 262 | **91,48** | **93,10** | **93,18** | **4,75** | 8 437,4 *(5 016,6 en ré-affichage)* |
| **NEMLAR (`external_test.jsonl`)** | 18 387 | 406 953 | **29,32** | **72,16** | **26,98** | **18,08** | 3 653,9 |
| **AlKhalil (`external_test_alkhalil.jsonl`)** | 117 710 | 900 946 | **37,09** | **75,53** | **43,97** | **19,98** | 2 992,7 |
| **Diagnostic (`diagnostic_test.jsonl`)** | 8 | 34 | **79,41** | **85,29** | **72,73** | **11,76** | 2 930,2 |

*(Note : les vitesses de `eval_summary.json` reflètent l'exécution complète enregistrée sur CPU ; `evaluate.py --show-only` affiche les métriques figées du rapport).*

---

## 3.4 Impact Mesuré de la Résolution sans Clitiques (Avant / Après)

L'ajout de la résolution sans proclitiques sur $V_m$ et $L_{mor}$ (sans réentraînement ni fuite de données) a produit des gains nets sur l'ensemble des corpus :

| Corpus | Exactitude stricte (Avant $\to$ Après) | Fallback OOV (Avant $\to$ Après) | Gain exactitude | Réduction fallback |
| :--- | :---: | :---: | :---: | :---: |
| **UD_Arabic-PADT (`test`)** | `91,02 %` $\to$ **`91,48 %`** | `5,58 %` $\to$ **`4,75 %`** | **+0,46 pt** | -0,83 pt |
| **AlKhalil (`external_test_alkhalil`)** | `31,18 %` $\to$ **`37,09 %`** | `35,35 %` $\to$ **`19,98 %`** | **+5,91 pts** | -15,37 pts |
| **NEMLAR (`external_test`)** | `24,97 %` $\to$ **`29,32 %`** | `32,03 %` $\to$ **`18,08 %`** | **+4,35 pts** | -13,95 pts |
| **Diagnostic (`diagnostic_test`)** | `70,59 %` $\to$ **`79,41 %`** | `23,53 %` $\to$ **`11,76 %`** | **+8,82 pts** | -11,77 pts |

---

## 3.5 Impact de l'Analyseur Morphologique Externe (`CAMeL Tools`)

Une seconde variante (`Lemm_BiLSTM_ExternalMorph/`) a été évaluée avec le même checkpoint `bilstm_filtered.pt` (sans réentraînement ni fuite de données), en activant `use_external_analyzer: true` (`calima-msa-r13` filtré strictement sur $V_l$) :

| Jeu de test | Exactitude Baseline $\to$ + CAMeL | Exact. Normalisée Baseline $\to$ + CAMeL | Fallback OOV Baseline $\to$ + CAMeL |
| :--- | :---: | :---: | :---: |
| **UD_Arabic-PADT (`test`)** | `91,48 %` $\to$ **`92,88 %`** | `93,10 %` $\to$ **`94,80 %`** | `4,75 %` $\to$ **`2,56 %`** |
| **NEMLAR (`external`)** | `29,32 %` $\to$ **`32,34 %`** | `72,16 %` $\to$ **`81,36 %`** | `18,08 %` $\to$ **`5,86 %`** |
| **AlKhalil (`external`)** | `37,09 %` $\to$ **`41,60 %`** | `75,53 %` $\to$ **`87,68 %`** | `19,98 %` $\to$ **`5,88 %`** |
| **Diagnostic (`diagnostic_test`)** | `79,41 %` $\to$ **`85,29 %`** | `85,29 %` $\to$ **`94,12 %`** | `11,76 %` $\to$ **`2,94 %`** |

---

## 3.6 Lecture Comparative Intra-Corpus vs Hors-Corpus

1. **Performance intra-domaine (`UD_Arabic-PADT test`) :** le modèle atteint **`91,48 %`** d'exactitude globale et **`93,18 %`** sur les mots ambigus, confirmant que le BiLSTM contextuel exploite efficacement le filtrage morphologique $L_{mor}$ lorsque le domaine et les conventions d'annotation sont alignés.
2. **Généralisation hors corpus (`AlKhalil` et `NEMLAR`) :** l'écart apparent entre l'exactitude stricte (`37,09 %` et `29,32 %`) et l'exactitude normalisée hors *tashkeel* (**`75,53 %`** sur AlKhalil et **`72,16 %`** sur NEMLAR) constitue un résultat scientifique majeur. Il démontre que dans **plus de 72 à 75 % des cas**, le modèle identifie le bon radical/lemme, et que la majorité des écarts stricts provient de divergences de conventions de vocalisation (présence du *sukun* et de la voyelle finale verbale dans AlKhalil/NEMLAR, absents dans PADT) ainsi que des mots OOV absents de $V_l$ issu de `PADT train`.
