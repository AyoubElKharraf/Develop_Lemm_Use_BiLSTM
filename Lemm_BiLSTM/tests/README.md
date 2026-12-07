# `tests/` — Tests Unitaires (Validation par Étape)

Ce dossier contient les tests `pytest` pour valider chaque brique avant de lancer l'entraînement complet.

## Fichiers à créer ici
1. **`test_data_and_mask.py`** *(Responsable : Toi — Lot 1)* :
   - Vérifier `remove_tashkeel()` et `normalize_arabic()` (unification des Alifs `أ إ آ -> ا`, suppression diacritiques et tatweel).
   - Vérifier que `parse_conllu_file()` ignore bien les lignes d'intervalle multi-mots (`4-5`) et conserve les lemmes vocalisés.
   - Vérifier qu'il n'y a aucune fuite de test dans `lmor.json`.
2. **`test_models.py`** *(Responsable : Ton Collègue — Lot 2)* :
   - Vérifier les dimensions de sortie `(B, T, |V_l|)` de `BiLSTMBaseline` et `BiLSTMFiltered`.
   - Vérifier qu'après masquage et Softmax, la probabilité de tout lemme hors masque (`mask == False`) est strictement `0.0`.
   - Vérifier l'absence de `NaN` lorsqu'un mot n'a aucun candidat (repli neutre `mask = True`) et que la rétropropagation (`loss.backward()`) fonctionne sans erreur.
