# PROGRESS.md — Suivi d'Avancement & Passation (Agent / Binôme)

> **À lire en premier par toi, ton collègue et tout agent IA (Antigravity) :**  
> Ce fichier est la source de vérité sur l'état exact du projet `Lemm_BiLSTM`. Mettez à jour les cases `[ ]` -> `[x]` et la section **Passation Active** à la fin de chaque séance.

---

## 1. Vue d'ensemble des Jalons

- [x] **Jalon 0 — Architecture & Squelette :** Structure modulaire `Lemm_BiLSTM/`, `config.yaml`, `README.md` (global + chaque sous-dossier), corpus bruts disponibles dans `../Dataset/`.
- [ ] **Jalon 1 — Développement étape par étape (Lot 1 & Lot 2 en parallèle)**
- [ ] **Jalon 2 — Entraînement, Évaluation Multi-Corpus (Dataset A & B) & Rapport final**

---

## 2. Checklist Lot 1 — Toi (Données, Morphologie & Inférence)

### Étape 1.1 : Configuration & Normalisation (`src/core/`)
- [ ] `src/core/__init__.py`
- [ ] `src/core/config.py` — Chargement validé de `config.yaml` (`@dataclass`), création des dossiers, fixation des seeds (`seed=42`), fallback `cuda -> cpu`.
- [ ] `src/core/arabic_utils.py` — `remove_tashkeel()` et `normalize_arabic()` (unification Alifs `أ إ آ -> ا`, suppression diacritiques & tatweel).

### Étape 1.2 : Acquisition & Prétraitement (`src/data_pipeline/`)
- [ ] `src/data_pipeline/__init__.py`
- [ ] `src/data_pipeline/download_data.py` — Copie/vérification de `UD_Arabic-PADT-master` (`../Dataset/UD_Arabic-PADT-master/`) vers `data/raw/`.
- [ ] `src/data_pipeline/preprocess.py` — Parsing CoNLL-U avec **filtrage strict des MWT (`4-5`)** -> `data/processed/{train,dev,test}.jsonl` (`tokens_norm` + `lemmas` vocalisés).
- [ ] Adaptation Dataset B dans `preprocess.py` -> `data/processed/external_test.jsonl` (depuis `../Dataset/Nemlar/` ou `../Dataset/AlkhalilCorpusLemmas/`).

### Étape 1.3 : Morphologie & Lexique (`src/morphology/`)
- [ ] `src/morphology/__init__.py`
- [ ] `src/morphology/morph_analyzer.py` — `BaseMorphAnalyzer` + interface CAMeL Tools / cache AlKhalil / fallback `train`.
- [ ] `src/morphology/vocab_lexicon.py` — Génération de `artifacts/vocab_words.json` ($V_m$), `vocab_lemmas.json` ($V_l$) et `lmor.json` ($L_{mor}$) depuis **`train.jsonl` uniquement** (zéro fuite).

### Étape 1.4 : Tests Lot 1 & Inférence CLI
- [ ] `tests/test_data_and_mask.py` — Tests unitaires normalisation arabe, filtrage MWT CoNLL-U et non-fuite de `lmor.json`.
- [ ] `src/engine/predict.py` — Inférence CLI (`--text "..." --model [baseline|filtered]`) affichant `(mot, lemme vocalisé, probabilité)`.

---

## 3. Checklist Lot 2 — Ton Collègue (Modèles, Dataset PyTorch, Entraînement & Évaluation)

### Étape 2.1 : Architectures Neuronales (`src/models/`)
- [ ] `src/models/__init__.py` — Exporte `BiLSTMBaseline` et `BiLSTMFiltered`.
- [ ] `src/models/bilstm_baseline.py` — `Embedding(128) -> BiLSTM(128x2=256) -> Dropout(0.3) -> Linear(|V_l|)`.
- [ ] `src/models/bilstm_filtered.py` — Même encodeur + **Logit Masking** (`logits.masked_fill(~candidate_mask, -1e9)`) avant Softmax.

### Étape 2.2 : Dataset & Masque 3D (`src/data_pipeline/`)
- [ ] `src/data_pipeline/dataset.py` — `LemmaDataset` + `pad_collate_fn` produisant `(B, T)` et `candidate_mask` `(B, T, |V_l|)` avec **repli anti-NaN** (`mask = True` si 0 candidat ou `<PAD>`).

### Étape 2.3 : Tests Lot 2
- [ ] `tests/test_models.py` — Vérifier shapes `(B, T, |V_l|)`, gradients (`backward()`), probas strictement nulles hors masque (`0.0`) et absence de `NaN`.

### Étape 2.4 : Entraînement & Benchmark (`src/engine/`)
- [ ] `src/engine/__init__.py`
- [ ] `src/engine/train.py` — Boucle d'entraînement (`--model baseline|filtered`, Adam `lr=0.001`, `CrossEntropyLoss(ignore_index=0)`, gradient clipping `1.0`, checkpoints dans `checkpoints/`).
- [ ] `src/engine/evaluate.py` — Évaluation comparative sur **Dataset A** (`test.jsonl`) et **Dataset B** (`external_test.jsonl`), export dans `reports/eval_summary.json`.

---

## 4. Checklist Jalon 2 — Exécution & Résultats Expérimentaux

- [ ] `pytest tests/test_data_and_mask.py -v` passe à 100 %
- [ ] `pytest tests/test_models.py -v` passe à 100 %
- [ ] Données générées (`train.jsonl`, `dev.jsonl`, `test.jsonl`, `external_test.jsonl`)
- [ ] Artefacts générés (`vocab_words.json`, `vocab_lemmas.json`, `lmor.json`)
- [ ] Entraînement `baseline` terminé -> `checkpoints/bilstm_baseline.pt`
- [ ] Entraînement `filtered` terminé -> `checkpoints/bilstm_filtered.pt`
- [ ] Évaluation comparative exécutée -> `reports/eval_summary.json`

### Tableau des résultats (à remplir après `evaluate.py`)
| Modèle | Dataset | Exactitude (%) | Taux d'erreur (%) | Exactitude Mots Ambigus (%) | Vitesse (mots/s) | Taux Fallback OOV (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **BiLSTM Baseline** | Dataset A (`UD_Arabic-PADT`) | - | - | - | - | - |
| **BiLSTM Filtré** | Dataset A (`UD_Arabic-PADT`) | - | - | - | - | - |
| **BiLSTM Baseline** | Dataset B (`NEMLAR / Alkhalil`) | - | - | - | - | - |
| **BiLSTM Filtré** | Dataset B (`NEMLAR / Alkhalil`) | - | - | - | - | - |

---

## 5. Passation Active (Instructions pour la prochaine séance / pour l'Agent)

- **Dernière mise à jour :** 2026-12-07
- **État actuel :** Le squelette complet `Lemm_BiLSTM/` est en place avec `config.yaml`, `requirements.txt`, un `README.md` principal (avec diagrammes Mermaid et répartition en binôme) et un `README.md` guide dans chaque sous-dossier. Aucun code `.py` n'est encore écrit volontairement pour avancer étape par étape.
- **Prochaine action exacte :**
  - **Pour Toi (Lot 1) :** commencer par l'Étape 1.1 (`src/core/config.py` puis `src/core/arabic_utils.py`).
  - **Pour Ton Collègue (Lot 2) :** commencer par l'Étape 2.1 (`src/models/bilstm_baseline.py` puis `src/models/bilstm_filtered.py`).
- **Règles impératives pour l'agent qui reprend le travail :**
  1. Lire le `README.md` du sous-dossier concerné avant de coder un fichier.
  2. Respecter les contrats de `config.yaml` (`embed_dim=128`, `hidden_dim=128`, `PAD=0`, `UNK=1`).
  3. Ne jamais introduire de fuite de données depuis `test.jsonl` ou `external_test.jsonl` dans `vocab_*.json` ou `lmor.json`.
  4. Cocher les cases ci-dessus et mettre à jour cette section après chaque étape validée.
