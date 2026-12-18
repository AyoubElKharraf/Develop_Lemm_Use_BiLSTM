# PROGRESS.md — Suivi d'Avancement & Passation (Agent / Binôme)

> **À lire en premier par Ayoub, Samir et tout agent IA (Antigravity) :**  
> Ce fichier est la source de vérité sur l'état exact du projet `Lemm_BiLSTM`. Mettez à jour les cases `[ ]` -> `[x]` et la section **Passation Active** à la fin de chaque séance.

---

## 1. Vue d'ensemble des Jalons

- [x] **Jalon 0 — Architecture & Squelette :** Structure modulaire `Lemm_BiLSTM/`, `config.yaml`, `README.md` (global + chaque sous-dossier), corpus bruts disponibles dans `../Dataset/`.
- [x] **Jalon 1 — Développement étape par étape (Lot 1 & Lot 2 en parallèle)**
- [x] **Jalon 2 — Entraînement, Évaluation Multi-Corpus (Dataset A & B) & Rapport final**

---

## 2. Checklist Lot 1 — Ayoub (Données, Morphologie & Inférence)

### Étape 1.1 : Configuration & Normalisation (`src/core/`)
- [x] `src/core/__init__.py`
- [x] `src/core/config.py` — Chargement validé de `config.yaml` (`@dataclass`), création des dossiers, fixation des seeds (`seed=42`), fallback `cuda -> cpu`.
- [x] `src/core/arabic_utils.py` — `remove_tashkeel()` et `normalize_arabic()` (unification Alifs `أ إ آ -> ا`, suppression diacritiques & tatweel).

### Étape 1.2 : Acquisition & Prétraitement (`src/data_pipeline/`)
- [x] `src/data_pipeline/__init__.py`
- [x] `src/data_pipeline/download_data.py` — Copie/vérification de `UD_Arabic-PADT-master` (`../Dataset/UD_Arabic-PADT-master/`) vers `data/raw/`.
- [x] `src/data_pipeline/preprocess.py` — Parsing CoNLL-U avec **filtrage strict des MWT (`4-5`)** -> `data/processed/{train,dev,test}.jsonl` (`tokens_norm` + `lemmas` vocalisés).
- [x] Adaptation Dataset B dans `preprocess.py` -> `data/processed/external_test.jsonl` (depuis `../Dataset/Nemlar/` ou `../Dataset/AlkhalilCorpusLemmas/`).

### Étape 1.3 : Morphologie & Lexique (`src/morphology/`)
- [x] `src/morphology/__init__.py`
- [x] `src/morphology/morph_analyzer.py` — `BaseMorphAnalyzer` + interface CAMeL Tools / cache AlKhalil / fallback `train`.
- [x] `src/morphology/vocab_lexicon.py` — Génération de `artifacts/vocab_words.json` ($V_m$), `vocab_lemmas.json` ($V_l$) et `lmor.json` ($L_{mor}$) depuis **`train.jsonl` uniquement** (zéro fuite).

### Étape 1.4 : Tests Lot 1 & Inférence CLI
- [x] `tests/conftest.py` — Ajout de `Lemm_BiLSTM/` au `PYTHONPATH` pour `pytest`.
- [x] `tests/test_data_and_mask.py` — Tests unitaires normalisation arabe, filtrage MWT CoNLL-U, non-fuite de `lmor.json` et masque `LemmaDataset` anti-`NaN`.
- [x] `src/engine/predict.py` — Inférence CLI (`--text "..."`) affichant `(mot, lemme vocalisé, probabilité)`.

---

## 3. Checklist Lot 2 — Samir (Modèles, Dataset PyTorch, Entraînement & Évaluation)

### Étape 2.1 : Architecture Neuronale (`src/models/`)
- [x] `src/models/__init__.py` — Exporte `BiLSTMFiltered`.
- [x] `src/models/bilstm_filtered.py` — `Embedding(128) -> BiLSTM(128x2=256) -> Dropout(0.3) -> Linear(|V_l|)` + **Logit Masking** (`logits.masked_fill(~safe_mask, -1e9)` avec repli neutre anti-`NaN`) avant Softmax.

### Étape 2.2 : Dataset & Masque 3D (`src/data_pipeline/`) *(repris par Ayoub)*
- [x] `src/data_pipeline/dataset.py` — `LemmaDataset` + `pad_collate_fn` produisant `(B, T)` et `candidate_mask` `(B, T, |V_l|)` avec **repli anti-NaN** (`mask = True` si 0 candidat ou `<PAD>`).

### Étape 2.3 : Tests Lot 2
- [x] `tests/test_models.py` — Shapes `(B, T, |V_l|)`, gradients (`backward()`), probas strictement nulles hors masque (`0.0`), absence de `NaN`, compatibilité `predict_sentence` et test bout-en-bout `train -> evaluate` (5/5 tests passés).

### Étape 2.4 : Entraînement & Benchmark (`src/engine/`)
- [x] `src/engine/__init__.py`
- [x] `src/engine/train.py` — Boucle d'entraînement du **BiLSTM Filtré** (Adam `lr=0.001`, `CrossEntropyLoss(ignore_index=0)`, gradient clipping `1.0`, checkpoint `checkpoints/bilstm_filtered.pt`).
- [x] `src/engine/evaluate.py` — Évaluation du **BiLSTM Filtré** sur **Dataset A** (`test.jsonl`) et **Dataset B** (`external_test.jsonl`), export dans `reports/eval_summary.json`.

---

## 4. Checklist Jalon 2 — Exécution & Résultats Expérimentaux

- [x] `pytest tests/test_data_and_mask.py -v` passe à 100 % (8/8 tests)
- [x] `pytest tests/test_models.py -v` passe à 100 % (6/6 tests)
- [x] Données générées (`train.jsonl`, `dev.jsonl`, `test.jsonl`, `external_test.jsonl`, `external_test_alkhalil.jsonl`, `diagnostic_test.jsonl`)
- [x] Artefacts générés (`vocab_words.json`, `vocab_lemmas.json`, `lmor.json`)
- [x] Entraînement terminé -> `checkpoints/bilstm_filtered.pt`
- [x] Évaluation exécutée -> `reports/eval_summary.json`

### Tableau des résultats (mesurés via `evaluate.py` sur CPU, avec CAMeL Tools `calima-msa-r13` + repli clitiques)
| Modèle | Dataset | Exactitude (%) | Exact. Normalisée (%) | Taux d'erreur (%) | Exactitude Mots Ambigus (%) | Vitesse (mots/s) | Taux Fallback OOV (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BiLSTM Filtré + CAMeL** | Dataset A (`UD_Arabic-PADT`) | `92.88` | `94.80` | `7.12` | `92.29` | `5954.0` | `2.56` |
| **BiLSTM Filtré + CAMeL** | Dataset B1 (`AlkhalilCorpusLemmas`) | `41.60` | `87.68` | `58.40` | `39.68` | `1591.3` | `5.88` |
| **BiLSTM Filtré + CAMeL** | Dataset B2 (`Nemlar`) | `32.34` | `81.36` | `67.66` | `25.35` | `2891.6` | `5.86` |
| **BiLSTM Filtré + CAMeL** | Diagnostic (`diagnostic_test.jsonl`) | `85.29` | `94.12` | `14.71` | `72.73` | `1962.7` | `2.94` |

> **Impact mesuré de CAMeL Tools (`use_external_analyzer: true`) par rapport à la baseline `Lemm_BiLSTM/` :**
> 1. **Chute massive du fallback OOV :** de `4.75 % -> 2.56 %` sur PADT, `18.08 % -> 5.86 %` sur NEMLAR, et `19.98 % -> 5.88 %` sur AlKhalil (soit plus de 3x moins de mots hors lexique).
> 2. **Généralisation hors corpus :** l'exactitude normalisée hors *tashkeel* atteint **`87.68 %`** sur AlKhalil (`+12.15 pts`) et **`81.36 %`** sur NEMLAR (`+9.20 pts`), confirmant que le modèle retrouve le bon lemme dans la grande majorité des cas dès que $L_{mor}$ est enrichi par un analyseur morphologique externe.

---

## 5. Passation Active (Instructions pour la prochaine séance / pour l'Agent)

- **Dernière mise à jour :** 2026-12-14
- **État actuel :** **Jalons 0, 1 et 2 terminés et validés sur les 3 corpus.** Modèle entraîné (`checkpoints/bilstm_filtered.pt`), tests unitaires validés (**14/14 passed**), inférence CLI (`predict.py --inspect-oov` avec séparation ponctuation + repli proclitiques/enclitiques) et interface Streamlit (`app.py` à 2 onglets avec résumé OOV, comparaison/graphiques des 3 jeux de test et inspection rapide d'erreurs) validées, évaluation multi-corpus exportée dans `reports/eval_summary.json` (`evaluate.py --show-only` et `--inspect-errors`). Option `morphology.use_external_analyzer` (`RuntimeMorphResolver` avec cache local, filtrage strict sur $V_l$ et repli gracieux si `camel-tools` absent) prête dans `config.yaml` (désactivée par défaut pour préserver la baseline).
- **Perspectives d'amélioration :**
  1. Installer `camel-tools` (ou brancher un cache complet AlKhalil Morpho Sys 2) et activer `use_external_analyzer: true` pour réduire le fallback OOV sans fuite.
  2. Ajouter un encodeur sous-lexical par caractères (`Char-CNN` / `Char-BiLSTM`) pour les mots OOV absents de $V_m$.
  3. Réentraîner le modèle avec le lexique enrichi et des conventions de vocalisation harmonisées entre corpus.
- **Prochaine action exacte :**
  - Projet prêt pour la démonstration et la soutenance (Ayoub & Samir).
- **Règles impératives pour l'agent qui reprend le travail :**
  1. Lire le `README.md` du sous-dossier concerné avant de coder un fichier.
  2. Respecter les contrats de `config.yaml` (`embed_dim=128`, `hidden_dim=128`, `PAD=0`, `UNK=1`).
  3. Ne jamais introduire de fuite de données depuis `test.jsonl` ou `external_test.jsonl` dans `vocab_*.json` ou `lmor.json`.
  4. Cocher les cases ci-dessus et mettre à jour cette section après chaque étape validée.
