# Résumé Complet du Projet — Lemmatiseur Arabe par BiLSTM Filtré

**Auteurs :** Ayoub & Samir — Master M2I (Faculté des Sciences d'Oujda, UMP)  
**Objectif :** Concevoir, entraîner, évaluer et déployer un lemmatiseur contextuel pour l'arabe standard moderne non vocalisé en couplant un réseau **BiLSTM** avec un **filtrage morphologique déterministe ($L_{mor}$)** avant la couche Softmax.

---

## 1. Définitions Fondamentales (Concepts Clés)

| Terme / Concept | Définition simple et rôle dans le projet |
| :--- | :--- |
| **Lemmatisation** | Opération consistant à ramener un mot fléchi ou agglutiné à sa forme canonique de dictionnaire (**lemme vocalisé**), ex. `يكتب` $\to$ `كَتَب`, `فالمهندس` $\to$ `مُهَندِس`. |
| **Tashkeel & Tatweel** | Le *tashkeel* regroupe les voyelles courtes et signes diacritiques arabes (`\u064B-\u065F`, `\u0670`) ; le *tatweel* (`ـ`) est le caractère d'allongement. En pratique, les textes arabes sont non vocalisés, ce qui crée de l'ambiguïté. |
| **Clitiques (Proclitiques / Enclitiques)** | Morphèmes attachés au radical : **proclitiques** au début (`و`, `ف`, `ب`, `ل`, `ك`, `س`, `ال`) et **enclitiques** pronominaux à la fin (`ه`, `ها`, `هم`, `هن`, `ك`, `كم`, `نا`). |
| **Ambiguïté morphologique** | Fait qu'un même mot non vocalisé puisse correspondre à plusieurs lemmes candidats (ex. `ذهب` $\to$ `ذَهَب` « or » ou `ذَهَبَ` « partir »). |
| **BiLSTM (Bidirectional LSTM)** | Réseau récurrent lisant la phrase dans les deux sens (gauche $\to$ droite et droite $\to$ gauche) pour capturer le contexte complet autour de chaque mot. |
| **Lexique morphologique $L_{mor}$** | Dictionnaire hors contexte associant chaque mot normalisé à la liste des identifiants de lemmes valides dans le vocabulaire cible $V_l$. |
| **Logit Masking (Masquage avant Softmax)** | Technique forçant à `-1e9` les scores bruts (*logits*) des lemmes impossibles selon $L_{mor}$ **avant** le Softmax, annulant leur probabilité (`exp(-1e9) ≈ 0`). |
| **OOV (*Out-Of-Vocabulary*) & Repli anti-`NaN`** | Un mot OOV est absent de $V_m$ ou de $L_{mor}$. Pour éviter une division `0/0 = NaN` dans le Softmax si aucun candidat n'est actif (OOV ou `<PAD>`), le masque bascule à tout `True` (*repli neutre*). |
| **Zéro fuite de données (*Data Leakage*)** | Règle stricte garantissant que les vocabulaires ($V_m$, $V_l$) et $L_{mor}$ sont construits **uniquement** sur `train.jsonl` (jamais à partir de `dev`, `test`, `NEMLAR` ou `AlKhalil`). |
| **Exactitude normalisée (`normalized_accuracy`)** | Taux de prédictions exactes après suppression du *tashkeel* sur le lemme prédit et le lemme attendu, permettant de distinguer les vraies erreurs lexicales des écarts diacritiques entre corpus. |

---

## 2. Architecture Globale du Projet

Le système complet s'articule autour de deux variantes comparables (**Baseline** dans `Lemm_BiLSTM/` et **Analyseur Externe CAMeL Tools** dans `Lemm_BiLSTM_ExternalMorph/`) pilotées par une interface unifiée (`dashboard_app.py`) :

```mermaid
flowchart TD
    subgraph Corpus ["Corpus Bruts (Dataset/)"]
        A["Dataset A : UD_Arabic-PADT\n(train / dev / test .conllu)"]
        B1["Dataset B1 : AlkhalilCorpusLemmas\n(.parquet)"]
        B2["Dataset B2 : NEMLAR\n(.xml)"]
    end

    subgraph Prep ["Phase 1 & 2 : Prétraitement & Lexique (Zéro Fuite)"]
        P["Normalisation arabe & Filtrage MWT\n(arabic_utils.py, preprocess.py)"]
        V["Construction V_m, V_l & L_mor\n(train.jsonl uniquement - vocab_lexicon.py)"]
    end

    subgraph Model ["Phase 3 & 4 : Dataset PyTorch & BiLSTM Filtré"]
        D["LemmaDataset + Masque 3D\n+ Repli clitiques & anti-NaN (dataset.py)"]
        M["BiLSTMFiltered\nEmbed(128) -> BiLSTM(256) -> Dropout(0.3) -> Linear(|V_l|)\n+ Logit Masking (-1e9 avant Softmax)"]
    end

    subgraph Ext ["Phase 6 : Enrichissement Externe (Optionnel)"]
        C["RuntimeMorphResolver\n(CAMeL Tools calima-msa-r13 + cache morph_cache.json)"]
    end

    subgraph Eval ["Phase 5 & 7 : Évaluation, Démo & Rapport"]
        E["evaluate.py : PADT + NEMLAR + AlKhalil\n(eval_summary.json, --show-only, --inspect-errors)"]
        UI["predict.py (--inspect-oov) & dashboard_app.py\n(Comparaison Baseline vs CAMeL Tools)"]
        R["rapport_latex_complet/main.pdf (18 pages)"]
    end

    A --> P
    B1 --> P
    B2 --> P
    P --> V
    P --> D
    V --> D
    C -. "Si mot absent de L_mor" .-> D
    D --> M
    M --> E
    M --> UI
    E --> UI
    E --> R
```

---

## 3. Déroulement Détaillé par Phases (Début $\to$ Fin)

### Phase 0 — Cadrage, Architecture & Initialisation
* **Pourquoi :** poser une base modulaire propre permettant le travail parallèle en binôme (Lot 1 Ayoub / Lot 2 Samir) avec des contrats d'interface figés.
* **Architecture & fichiers :** création de `Lemm_BiLSTM/`, `config.yaml`, `requirements.txt`, `PROGRESS.md` et des `README.md` par sous-dossier.
* **Outils & techniques :** `Python 3.12 / 3.14`, `PyYAML`, `@dataclass` (`src/core/config.py`), reproductibilité (`seed=42`), détection automatique GPU/CPU (`resolve_device`).

---

### Phase 1 — Acquisition & Prétraitement des Données (`src/core/` & `src/data_pipeline/`)
* **Pourquoi :** transformer des formats hétérogènes (`.conllu`, `.xml`, `.parquet`) en séquences JSONL uniformes `{"tokens_norm": [...], "lemmas": [...]}` sans fuite ni bruit syntaxique.
* **Architecture de la phase :**
  ```text
  UD_Arabic-PADT (.conllu) ─► Exclusion MWT ("4-5") + normalize_arabic() ─► train/dev/test.jsonl
  NEMLAR (.xml)            ─► Filtrage ("+" / non-arabe) + normalize_arabic() ─► external_test.jsonl
  AlKhalil (.parquet)      ─► Lecture alignée + normalize_arabic()         ─► external_test_alkhalil.jsonl
  ```
* **Outils & techniques :**
  * `conllu` (`parse_incr` en streaming), `xml.etree.ElementTree`, `pandas` + `fastparquet` (retenu pour contourner le blocage Windows DLL de `pyarrow`).
  * Normalisation (`arabic_utils.py`) : `remove_tashkeel()` + unification des Alifs (`أ إ آ ٱ -> ا`) uniquement sur les mots d'entrée, tout en conservant la vocalisation exacte des lemmes cibles.

---

### Phase 2 — Construction des Vocabulaires & du Lexique $L_{mor}$ (`src/morphology/`)
* **Pourquoi :** figer les espaces d'entrée ($V_m$) et de sortie ($V_l$) et construire le dictionnaire de filtrage $L_{mor}$ sans aucune fuite depuis les jeux de test.
* **Architecture & fichiers :**
  * `vocab_lexicon.py` lit **uniquement** `train.jsonl` (`6 075` phrases).
  * Produit `artifacts/vocab_words.json` (`|V_m| = 20 430` avec `<PAD>=0`, `<UNK>=1`), `vocab_lemmas.json` (`|V_l| = 13 551`), et `lmor.json` (`20 428` entrées dont `2 213` ambiguës = `10,83 %`).
* **Outils & techniques :** `BaseMorphAnalyzer`, `TrainCacheMorphAnalyzer`, `AlKhalilCacheMorphAnalyzer`, `CamelMorphAnalyzer`.

---

### Phase 3 — Modélisation Neuronale & Dataset PyTorch (`src/models/` & `dataset.py`)
* **Pourquoi :** connecter efficacement les séquences et le masque morphologique 3D au réseau neuronal tout en garantissant l'absence de `NaN`.
* **Architecture interne du modèle (`BiLSTMFiltered`) :**
  ```text
  word_ids (B, T)
     └─► Embedding(20430, 128, padding_idx=0)
           └─► pack_padded_sequence(lengths)
                 └─► BiLSTM(128 par sens -> 256)
                       └─► Dropout(0.3) -> Linear(256 -> 13551) = logits (B, T, |V_l|)
                             └─► masked_fill(~ensure_safe_mask(candidate_mask), -1e9)
                                   └─► Softmax / CrossEntropyLoss(ignore_index=0)
  ```
* **Outils & techniques :** `PyTorch` (`nn.Embedding`, `nn.LSTM`, `pack_padded_sequence`, `pad_collate_fn`), repli neutre anti-`NaN` (`mask = True` sur toute la ligne pour `<PAD>` et OOV).

---

### Phase 4 — Entraînement & Validation (`src/engine/train.py`)
* **Pourquoi :** apprendre à désambiguïser les lemmes candidats en contexte sur `UD_Arabic-PADT`.
* **Outils & techniques :** optimiseur `Adam` (`lr = 0.001`), `CrossEntropyLoss(ignore_index=0)`, *gradient clipping* (`1.0`), `batch_size = 32`, `max_seq_len = 57`, `tqdm`.
* **Résultat d'entraînement :** meilleur modèle sélectionné à l'**époque 3** (`dev_acc = 90,14 %`, `train_acc = 97,69 %`), sauvegardé dans `checkpoints/bilstm_filtered.pt` (`25,4 Mo`).

---

### Phase 5 — Évaluation Multi-Corpus, Diagnostic & Résolution Clitique
* **Pourquoi :** prouver la généralisation sur deux corpus externes jamais vus (`NEMLAR`, `AlKhalil`), comprendre les causes d'écarts et corriger les faiblesses sans fuite de données.
* **Améliorations apportées :**
  1. **Résolution sans proclitiques/enclitiques (`generate_clitic_candidates`) :** détache `و، ف، ب، ل، ك، س، ال، لل` et `ه، ها، هم، هن، ك، كم، نا` lorsque le mot brut est absent de $L_{mor}$ / $V_m$.
  2. **Séparation de la ponctuation en inférence (`tokenize_for_inference`) :** évite que `"يوم."` ou `"المسجد."` ne tombent en OOV.
  3. **Métrique `normalized_accuracy` :** isole les écarts purement diacritiques (*tashkeel* / *sukun* / voyelle finale).
  4. **Outils d'inspection :** `evaluate.py --show-only` (barres ASCII), `--inspect-errors` (catégorisation *Vocalisation / OOV / L_mor*) et `predict.py --inspect-oov`.

---

### Phase 6 — Branchement de l'Analyseur Externe `CAMeL Tools` (`Lemm_BiLSTM_ExternalMorph/`)
* **Pourquoi :** réduire drastiquement les `~18–20 %` de mots OOV sur les corpus externes sans réentraîner le modèle ni toucher à la baseline.
* **Architecture & techniques :**
  * Copie isolée `Lemm_BiLSTM_ExternalMorph/` avec `use_external_analyzer: true` dans `config.yaml`.
  * Installation de `camel-tools 1.6.0` (module morphologique) + base `morphology-db-msa-r13` (`calima-msa-r13`).
  * `RuntimeMorphResolver` : interroge `CAMeL Tools` uniquement à la volée pour les mots absents de `lmor.json`, supprime les suffixes de sens (`_1`, `_2`), aligne sur $V_l$ (exact puis hors-*tashkeel*), met en cache par lots dans `artifacts/morph_cache.json` (sauvegarde tous les 500 ajouts + `atexit`), et bascule gracieusement si absent.

---

### Phase 7 — Interfaces, Tests Automatisés, Rapport LaTeX & Livraison
* **Outils utilisés :**
  * **`pytest` :** `14/14` tests unitaires et bout-en-bout (`8` tests données/masque/clitiques/résolveur + `6` tests modèle/entraînement/évaluation/inspection) validés dans les **deux** dossiers.
  * **`Streamlit` :** `app.py` (par variante) et `dashboard_app.py` (tableau de bord unifié à 2 onglets principaux $\times$ 2 sous-onglets comparant Baseline vs CAMeL Tools).
  * **`XeLaTeX` (MiKTeX) :** `rapport_latex_complet/main.pdf` (**18 pages** compilées) + guides `docs/rapport_md/` et `COMMANDES_EXECUTION.md`.
  * **Livraison :** archive propre `Projet_Lemm_BiLSTM_Rendu.zip` (`69,21 Mo`, `106` fichiers) et dépôt GitHub synchronisé.

---

## 4. Tableau Récapitulatif de l'Évolution des Résultats

| Jeu de test | Étape 1 : Baseline brute | Étape 2 : + Repli clitiques (`Lemm_BiLSTM/`) | Étape 3 : + CAMeL Tools (`Lemm_BiLSTM_ExternalMorph/`) |
| :--- | :---: | :---: | :---: |
| **`UD_Arabic-PADT` (`test.jsonl`)** | `91,02 %` *(fallback 5,58 %)* | `91,48 %` \| Norm. `93,10 %` *(fallback 4,75 %)* | **`92,88 %`** \| Norm. **`94,80 %`** *(fallback **2,56 %**)* |
| **`NEMLAR` (`external_test.jsonl`)** | `24,97 %` *(fallback 32,03 %)* | `29,32 %` \| Norm. `72,16 %` *(fallback 18,08 %)* | **`32,34 %`** \| Norm. **`81,36 %`** *(fallback **5,86 %**)* |
| **`AlKhalil` (`external_test_alkhalil.jsonl`)** | `31,18 %` *(fallback 35,35 %)* | `37,09 %` \| Norm. `75,53 %` *(fallback 19,98 %)* | **`41,60 %`** \| Norm. **`87,68 %`** *(fallback **5,88 %**)* |
| **`Diagnostic` (`diagnostic_test.jsonl`)** | `70,59 %` *(fallback 23,53 %)* | `79,41 %` \| Norm. `85,29 %` *(fallback 11,76 %)* | **`85,29 %`** \| Norm. **`94,12 %`** *(fallback **2,94 %**)* |

---

## 5. Synthèse des Livrables Finaux

* **Code & Tests :** `Lemm_BiLSTM/` (Baseline) et `Lemm_BiLSTM_ExternalMorph/` (+ CAMeL Tools) — `14/14` tests `pytest` chacun.
* **Démonstration Interactive :** `dashboard_app.py` (`python -m streamlit run dashboard_app.py`) et `COMMANDES_EXECUTION.md`.
* **Documentation & Rapport :** `README.md`, `PROGRESS.md`, `docs/rapport_md/`, `rapport_latex/` (origine) et `rapport_latex_complet/main.pdf` (version complète 18 pages).
* **Archive de rendu :** `Projet_Lemm_BiLSTM_Rendu.zip`.
