# `src/data_pipeline/` — Acquisition, Prétraitement & Batching PyTorch

Ce sous-dossier transforme les corpus bruts en lots PyTorch prêts pour l'entraînement et l'évaluation.

## Fichiers à créer ici
1. **`__init__.py`** : initialise le package Python `src.data_pipeline`.
2. **`download_data.py`** *(Responsable : Ayoub — Lot 1)* :
   - Copier les fichiers `.conllu` depuis `../../Dataset/UD_Arabic-PADT-master/` vers `data/raw/` (ou les télécharger depuis GitHub si absents).
3. **`preprocess.py`** *(Responsable : Ayoub — Lot 1)* :
   - `parse_conllu_file(conllu_path)` : lire les fichiers CoNLL-U en **excluant les tokens multi-mots** (`4-5`, ne garder que les IDs entiers).
   - Extraire `tokens_norm` (normalisés avec `arabic_utils`) et `lemmas` (vocalisés d'origine).
   - Sauvegarder `data/processed/{train,dev,test}.jsonl`.
   - Prévoir le support des deux corpus externes (`Nemlar` -> `external_test.jsonl`, `AlkhalilCorpusLemmas` -> `external_test_alkhalil.jsonl`, option `--dataset-b both --only-dataset-b`) avec la **même normalisation**.
4. **`dataset.py`** *(repris par Ayoub)* :
   - Classe `LemmaDataset(Dataset)` : convertit les phrases en `word_ids`, `lemma_ids` et construit le masque binaire des candidats via `lmor.json`.
   - `resolve_lmor_candidates()` & `resolve_word_id()` : résolution directe puis sans proclitiques/enclitiques (et via `RuntimeMorphResolver` optionnel) avant repli anti-`NaN`.
   - **Repli anti-NaN :** si un mot n'a aucun candidat ou est un `<PAD>`, mettre tout son vecteur masque à `True`.
   - Fonction `pad_collate_fn(batch)` : retourne les tenseurs paddés `(B, T)` pour les mots/lemmes et `(B, T, |V_l|)` pour `candidate_mask`.
