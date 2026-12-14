# 4. Contraintes, Décisions Techniques et Analyse des Erreurs

## 4.1 Synthèse des Contraintes Rencontrées et Décisions Prises

| Contrainte identifiée | Ce qui a été fait | Pourquoi ce choix a été retenu | Ce qui a été écarté ou reporté |
| :--- | :--- | :--- | :--- |
| **Règle stricte zéro fuite de données** | Construction de $V_m$, $V_l$ et $L_{mor}$ uniquement sur `PADT train` ; analyseur externe limité au runtime sur mots OOV et filtré sur $V_l$. | Garantit la validité scientifique de l'évaluation sur `PADT test`, `NEMLAR` et `AlKhalil`. | Pré-remplir `lmor.json` avec les mots ou lemmes de `test` ou des corpus B. |
| **Risque de `0/0 = NaN` sur mots OOV / `<PAD>`** | Double repli neutre (`mask = True` sur toute la ligne) dans `LemmaDataset`, `build_candidate_mask` et `BiLSTMFiltered.ensure_safe_mask`, avec masquage à `-1e9`. | Évite toute divergence numérique (`NaN` ou `inf`) dans Softmax et `CrossEntropyLoss` même si un mot est inconnu. | Laisser le masque tout à `False` ou utiliser `-inf` brut pouvant produire `NaN` si la cible est masquée. |
| **Couverture limitée de $L_{mor}$ et clitiques attachés hors PADT** | Ajout de `generate_clitic_candidates` (proclitiques + enclitiques pronominaux) en repli sur $L_{mor}$ et $V_m$ sans modifier les artefacts. | Réduit le fallback OOV de `~15 points` sur AlKhalil/NEMLAR sans réentraînement ni fuite. | Réentraîner un modèle complet avec un segmenteur externe lourd. |
| **Conventions de vocalisation divergentes (`PADT` vs `NEMLAR`/`AlKhalil`)** | Ajout de la métrique `normalized_accuracy` (hors *tashkeel*) dans `evaluate.py` et `app.py`, en complément de l'exactitude stricte. | Permet d'expliquer objectivement l'écart entre `29–37 %` (strict) et `72–75 %` (normalisé). | Modifier les lemmes cibles des corpus B pour gonfler artificiellement le score strict. |
| **Absence de `camel_tools` dans `.venv` & blocage DLL `pyarrow` sous Windows** | Détection de `camel_tools: False`, création de `RuntimeMorphResolver` avec repli gracieux, et installation de `fastparquet` pour lire `.parquet`. | Assure la reproductibilité sur CPU Windows sans bloquer le pipeline si la dépendance externe manque. | Rendre `camel-tools` obligatoire au démarrage. |
| **Ponctuation collée en démonstration (`"يوم."`, `"المسجد."`)** | Ajout de `tokenize_for_inference()` dans `arabic_utils.py`, utilisé par `predict.py` et `app.py`. | Évite que la ponctuation collée n'envoie des mots connus en `OOV (repli)`. | Modifier le prétraitement CoNLL-U de `train.jsonl`. |
| **Volume des corpus externes (> 1,3M tokens) et gel pré-soutenance** | Ajout de `--show-only` (lecture instantanée de `eval_summary.json`) et `--inspect-errors` borné (`max_sentences=200`, `limit_errors=15`). | Permet une démonstration rapide en soutenance tout en gardant `checkpoints/bilstm_filtered.pt` et `eval_summary.json` figés. | Recalculer 1,3M de tokens en direct à chaque clic dans Streamlit. |

---

## 4.2 Analyse Typologique des Erreurs et Cas OOV

Grâce aux outils d'inspection ajoutés (`predict.py --inspect-oov`, `evaluate.py --inspect-errors` et l'onglet *Comparaison* de `app.py`), les erreurs observées se répartissent en trois catégories nettes :

### 1. Écarts de vocalisation (*tashkeel*) — majorité des erreurs sur Dataset B
Sur un échantillon inspecté de `NEMLAR` (`external_test.jsonl`), des mots parfaitement reconnus par le modèle sont comptés faux en exactitude stricte uniquement pour une voyelle finale ou un *sukun* :
* `وتدور` : attendu `دَارَ` vs prédit `دَار` (confiance `1.0000`, `L_mor (1)`).
* `حول` : attendu `حَوْل` vs prédit `حَولَ` (confiance `0.9718`, `L_mor (2)`).
* `فالاب` : attendu `أَبّ` vs prédit `أَب` (confiance `0.6715`, `L_mor (2)`).

### 2. Cas `OOV (repli)` — absence du mot dans $V_m$ et $L_{mor}$
Lorsque le mot (même après détachement des clitiques) est absent de `lmor.json`, le masque passe en repli neutre sur les `13 551` lemmes de $V_l$ et l'entrée du BiLSTM reçoit `<UNK>`. La distribution de probabilité devient alors très plate (`~0.0002` à `0.0008`), favorisant des lemmes fréquents du corpus d'entraînement :
* Exemples sur `diagnostic_test.jsonl` : `يطور` $\to$ `مَصدَر` (`0.0003`), `البرمجيات` $\to$ `أَنَّ` (`0.0003`), `السائح` $\to$ `أَعلَن` (`0.0003`).
* Exemples sur `NEMLAR` : `العشب` $\to$ `أَعلَن` (`0.0006`) ou `دِمَشق` (`0.0007`), `الرطب` $\to$ `دِمَشق` (`0.0008`).

### 3. Erreurs `L_mor / contexte` et bruit d'annotation
Plus rares sur `UD_Arabic-PADT` (`< 7 %` sur les mots ambigus), elles proviennent soit d'une ambiguïté contextuelle non résolue, soit d'un bruit d'annotation dans le corpus source (ex. `الاستاذ` annoté comme lemme non vocalisé `الاستاذ` à `0.6825` dans `PADT train` au lieu de `أُستَاذ`).
