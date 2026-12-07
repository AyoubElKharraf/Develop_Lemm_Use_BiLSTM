# `src/morphology/` — Analyse Morphologique & Lexique $L_{mor}$

*(Responsable : Ayoub — Lot 1)*

Ce sous-dossier gère l'analyse morphologique hors contexte et la construction des vocabulaires et du dictionnaire de filtrage.

## Fichiers à créer ici
1. **`__init__.py`** : initialise le package Python `src.morphology`.
2. **`morph_analyzer.py`** :
   - Définir une interface commune `BaseMorphAnalyzer` avec une méthode `get_candidate_lemmas(word_norm: str) -> list[str]`.
   - Implémenter un adaptateur pour **CAMeL Tools** et/ou un analyseur par cache **AlKhalil Morpho Sys 2** (plus un mode *fallback* basé sur `train.jsonl` si l'outil externe n'est pas installé).
3. **`vocab_lexicon.py`** :
   - Lire **uniquement** `data/processed/train.jsonl` (zéro fuite depuis `dev`, `test` ou `external_test`).
   - Construire et sauvegarder `artifacts/vocab_words.json` ($V_m$) et `artifacts/vocab_lemmas.json` ($V_l$) avec `<PAD>=0` et `<UNK>=1`.
   - Interroger l'analyseur morphologique et fusionner avec les paires `(mot, lemme)` observées dans `train.jsonl` pour générer `artifacts/lmor.json` (`mot_norm -> [IDs lemmes dans V_l]`).
