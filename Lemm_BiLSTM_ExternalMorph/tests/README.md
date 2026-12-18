# `tests/` — Tests Unitaires (Validation par Étape)

Ce dossier contient les tests `pytest` pour valider chaque brique avant de lancer l'entraînement complet.

## Fichiers présents ici (14/14 tests validés)
1. **`conftest.py`** : ajoute la racine `Lemm_BiLSTM/` au `PYTHONPATH` pour `pytest`.
2. **`test_data_and_mask.py`** *(8 tests — Lot 1)* :
   - `remove_tashkeel()`, `normalize_arabic()`, filtrage MWT CoNLL-U, non-fuite de `lmor.json`, masque `LemmaDataset` anti-`NaN`, résolution clitique (`proclitiques` + `enclitiques`), `tokenize_for_inference()` et `RuntimeMorphResolver` (filtrage $V_l$, cache, repli gracieux).
3. **`test_models.py`** *(6 tests — Lot 2)* :
   - Shapes `(B, T, |V_l|)` de `BiLSTMFiltered`, probabilités nulles hors masque (`0.0`), absence de `NaN` et `backward()`, compatibilité `predict_sentence`, pipeline bout-en-bout `train -> evaluate`, et inspection détaillée (`predict_sentence_detailed`, `inspect_split_errors`).
