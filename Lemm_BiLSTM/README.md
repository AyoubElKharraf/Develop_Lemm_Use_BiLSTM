# Lemmatiseur Arabe par BiLSTM avec Couche de Filtrage Morphologique

Projet réalisé par **Ayoub & Samir** dans le cadre du module **Application de l'apprentissage profond au Traitement Automatique du Langage Naturel (NLP)** — **Master M2I**.

---

## Table des matières
1. [Problématique & Concept Clé](#1-problématique--concept-clé)
2. [Diagramme Global du Pipeline](#2-diagramme-global-du-pipeline)
3. [Architecture Détaillée du Modèle (BiLSTM Filtré)](#3-architecture-détaillée-du-modèle-bilstm-filtré)
4. [Stratégie Multi-Corpus & Protocole d'Évaluation](#4-stratégie-multi-corpus--protocole-dévaluation)
5. [Structure Modulaire du Projet](#5-structure-modulaire-du-projet)
6. [Répartition des Tâches en Binôme (Ayoub & Samir)](#6-répartition-des-tâches-en-binôme-ayoub--samir)
7. [Installation & Guide d'Exécution](#7-installation--guide-dexécution)
8. [Références & Suivi](#8-références--suivi)

---

## 1. Problématique & Concept Clé

### L'ambiguïté morphologique de l'arabe
En arabe standard moderne non vocalisé (absence des signes diacritiques / *tashkeel*), un même mot de surface peut correspondre à plusieurs lemmes et catégories grammaticales selon son contexte syntaxique (en moyenne **~4.7 lemmes candidats** par mot, pour **22.48 %** d'ambiguïté morphologique).

### Limite du BiLSTM Filtré
- **BiLSTM Filtré (Logit Masking) :** couple le réseau contextuel avec un **lexique morphologique hors contexte** $L_{mor}$ (issu d'AlKhalil Morpho Sys / CAMeL Tools). Pour chaque mot $w_t$, un masque binaire $M_t \in \{0, 1\}^{|V_l|}$ force à $-\infty$ (en pratique `-1e9`) les logits des lemmes incompatibles **avant** le Softmax :

$$s'_{t,j} = \begin{cases} s_{t,j} & \text{si } M_{t,j} = 1 \text{ (lemme candidat dans } L_{mor}\text{)} \\ -10^9 & \text{si } M_{t,j} = 0 \text{ (lemme exclu)} \end{cases}$$

La probabilité des candidats hors lexique devient strictement nulle ($\lim_{x \to -\infty} e^x = 0$), concentrant toute la masse probabiliste sur les lemmes morphologiquement valides.

> **Objectif de référence :**
> - **BiLSTM Filtré :** `89.06 %` d'exactitude (`10.94 %` d'erreur, soit **-8.30 points d'erreur**)

---

## 2. Diagramme Global du Pipeline

```mermaid
flowchart TD
    A["Corpus A : UD_Arabic-PADT (.conllu)"] --> B["Étape 1 : Prétraitement CoNLL-U\n(Filtrage MWT & Normalisation arabe)"]
    B --> C["train.jsonl / dev.jsonl / test.jsonl"]

    C --> D["Étape 2 : Analyse Morphologique\n(train_cache / RuntimeMorphResolver optionnel)"]
    C --> E["Étape 3 : Construction Vocabulaires\n(V_m, V_l & L_mor depuis train uniquement)"]
    D --> E

    C --> F["Étape 4 : Dataset PyTorch & Batching\n(word_ids, lemma_ids, Repli clitiques & anti-NaN)"]
    E --> F

    F --> G2["BiLSTM Filtré\n(Logit Masking -1e9 avant Softmax)"]

    G2 --> H["Étape 5 : Entraînement (train/dev)\n& Checkpoint (bilstm_filtered.pt)"]

    B2["Corpus B : NEMLAR & AlKhalil\n(Tests externes indépendants)"] --> I["external_test.jsonl\nexternal_test_alkhalil.jsonl"]
    H --> J["Étape 6 : Évaluation 3 Corpus\n(PADT test + NEMLAR + AlKhalil)"]
    I --> J
    J --> K["reports/eval_summary.json\n(Accuracy, Norm., Ambigus, Fallback, Mots/s)"]
    H --> L["Inférence CLI (predict.py --inspect-oov)\n& Interface Web (app.py)"]
    K --> L
```

---

## 3. Architecture Détaillée du Modèle (BiLSTM Filtré)

```mermaid
flowchart LR
    W["Mot normalisé w_t"] --> EMB["Embedding (128)"]
    EMB --> FWD["LSTM Gauche -> Droite (128)"]
    EMB --> BWD["LSTM Droite -> Gauche (128)"]
    FWD --> CAT["Concaténation h_t (256) + Dropout (0.3)"]
    BWD --> CAT
    CAT --> LIN["Couche Linéaire -> Logits s_t (|V_l|)"]

    LIN --> MASK["Filtré : masked_fill(~M_t, -1e9)"]
    LMOR["Lexique L_mor -> Masque binaire M_t"] --> MASK
    MASK --> SOFT["Softmax(s'_t) renormalisé"]

    SOFT --> OUT2["Lemme prédit (BiLSTM Filtré)"]
```

**Sécurité anti-NaN :** si un mot est inconnu du lexique $L_{mor}$ (ex. nom propre hors vocabulaire) ou correspond au token `<PAD>`, le masque bascule automatiquement sur un repli neutre (`mask = True` sur toute la ligne) afin d'éviter toute division par zéro dans le Softmax.

---

## 4. Stratégie Multi-Corpus & Protocole d'Évaluation

Les corpus bruts sont centralisés dans `../Dataset/` et exploités selon deux rôles distincts :

| Rôle | Corpus | Format | Objectif |
| :--- | :--- | :--- | :--- |
| **Dataset A (Principal)** | `UD_Arabic-PADT-master` | CoNLL-U (`train`, `dev`, `test`) | Construction de $V_m$, $V_l$, $L_{mor}$ (sur `train` uniquement), entraînement, validation et test interne. |
| **Dataset B (Externe)** | `Nemlar` / `AlkhalilCorpusLemmas` | XML / Données annotées | Test final indépendant sur un domaine/style jamais vu pour prouver la généralisation. |

### Règles de rigueur scientifique
1. **Zéro fuite de données (*Data Leakage*) :** `vocab_words.json`, `vocab_lemmas.json` et `lmor.json` sont construits exclusivement à partir de `train.jsonl` (et de l'analyseur hors contexte), jamais à partir de `test.jsonl` ou du Dataset B.
2. **Filtrage CoNLL-U strict :** les lignes d'intervalle multi-mots (Multi-Word Tokens, ex. `4-5`) sont exclues ; seuls les tokens syntaxiques à identifiant entier sont conservés.
3. **Métriques comparées :** exactitude stricte (*Accuracy*), exactitude normalisée hors *tashkeel* (`normalized_accuracy`), taux d'erreur, exactitude sur les mots ambigus ($|L(w_t)| > 1$), vitesse d'inférence (mots/seconde) et taux de *fallback* OOV.

---

## 5. Structure Modulaire du Projet

```text
Lemm_BiLSTM/
├── README.md                          # Documentation technique et guide d'utilisation
├── PROGRESS.md                        # Suivi des jalons, répartition binôme et résultats
├── config.yaml                        # Hyperparamètres, chemins & section morphology
├── requirements.txt                   # Dépendances Python
├── app.py                             # Interface web Streamlit (2 onglets : Lemmatiseur & Comparaison)
│
├── data/
│   ├── raw/                           # Données brutes (.conllu)
│   └── processed/                     # JSONL ({train, dev, test, external_test, external_test_alkhalil, diagnostic_test}.jsonl)
│
├── artifacts/                         # Vocabulaires figés & lexique morphologique
│   ├── vocab_words.json               # V_m : token2id / id2token
│   ├── vocab_lemmas.json              # V_l : token2id / id2token (lemmes vocalisés)
│   └── lmor.json                      # L_mor : mot normalisé -> [IDs lemmes candidats]
│
├── checkpoints/                       # Meilleurs poids sauvegardés (bilstm_filtered.pt)
├── reports/                           # Résumés d'évaluation (eval_summary.json)
│
├── src/
│   ├── __init__.py
│   ├── core/                          # Configuration, reproductibilité & normalisation arabe
│   │   ├── __init__.py
│   │   ├── config.py                  # Chargement YAML (@dataclass), MorphologyConfig & seeds
│   │   └── arabic_utils.py            # Suppression tashkeel/tatweel, Alifs, ponctuation & clitiques
│   │
│   ├── data_pipeline/                 # Acquisition, parsing CoNLL-U & Dataset PyTorch
│   │   ├── __init__.py
│   │   ├── download_data.py           # Téléchargement / vérification UD_Arabic-PADT
│   │   ├── preprocess.py              # Extraction PADT, NEMLAR & AlKhalil -> JSONL
│   │   └── dataset.py                 # LemmaDataset, pad_collate_fn, résolution clitique & anti-NaN
│   │
│   ├── morphology/                    # Analyse morphologique & construction du lexique
│   │   ├── __init__.py
│   │   ├── morph_analyzer.py          # BaseMorphAnalyzer, RuntimeMorphResolver (cache + repli gracieux)
│   │   └── vocab_lexicon.py           # Génération de V_m, V_l et lmor.json sans fuite
│   │
│   ├── models/                        # Architecture neuronale PyTorch
│   │   ├── __init__.py
│   │   └── bilstm_filtered.py         # BiLSTMFiltered avec masquage déterministe des logits (-1e9)
│   │
│   └── engine/                        # Entraînement, évaluation & inférence CLI
│       ├── __init__.py
│       ├── train.py                   # Boucle d'entraînement (Adam, CrossEntropy, gradient clipping)
│       ├── evaluate.py                # Évaluation 3 corpus, --show-only (ASCII) & --inspect-errors
│       └── predict.py                 # Inférence CLI (--text, --inspect-oov)
│
└── tests/                             # Suite de tests unitaires (14/14)
    ├── conftest.py                    # Ajout de Lemm_BiLSTM/ au PYTHONPATH pour pytest
    ├── test_data_and_mask.py          # Normalisation, MWT, non-fuite, clitiques & RuntimeMorphResolver (8 tests)
    └── test_models.py                 # Shapes, gradients, probas nulles, train->eval & inspection (6 tests)
```

---

## 6. Répartition des Tâches en Binôme (Ayoub & Samir)

Chaque sous-dossier contient son propre `README.md` détaillant les fichiers, fonctions et règles à implémenter étape par étape. Pour travailler en parallèle sans conflits :

### Lot 1 — Ayoub (Données, Morphologie & Inférence)
| Ordre | Sous-dossier | Fichiers à créer | Objectif pédagogique |
| :---: | :--- | :--- | :--- |
| **1** | `src/core/` | `config.py`, `arabic_utils.py` | Charger `config.yaml`, fixer les seeds et maîtriser la normalisation arabe (tashkeel, Alifs). |
| **2** | `src/data_pipeline/` | `download_data.py`, `preprocess.py` | Lire CoNLL-U en filtrant les MWT (`4-5`) et générer `{train,dev,test,external_test}.jsonl`. |
| **3** | `src/morphology/` | `morph_analyzer.py`, `vocab_lexicon.py` | Interfacer AlKhalil / CAMeL Tools et construire `vocab_words.json`, `vocab_lemmas.json`, `lmor.json` (train uniquement). |
| **4** | `tests/` | `test_data_and_mask.py` | Valider la normalisation, le parsing CoNLL-U et l'absence de fuite de données. |
| **5** | `src/engine/` | `predict.py` | Construire l'interface CLI pour lemmatiser une phrase arabe en direct. |

### Lot 2 — Samir (Dataset PyTorch, Modèles BiLSTM, Entraînement & Benchmark)
| Ordre | Sous-dossier | Fichiers à créer | Objectif pédagogique |
| :---: | :--- | :--- | :--- |
| **1** | `src/models/` | `__init__.py`, `bilstm_filtered.py` | Implémenter le **BiLSTM Filtré** avec **Logit Masking** (`-1e9` avant Softmax). |
| **2** | `src/data_pipeline/` | `dataset.py` *(repris par Ayoub)* | Gérer le batching (`LemmaDataset`, `pad_collate_fn`), le masque 3D `(B, T, \|V_l\|)` et le repli anti-NaN. |
| **3** | `tests/` | `test_models.py` | Vérifier les shapes, les gradients, les probas nulles hors masque et l'anti-NaN. |
| **4** | `src/engine/` | `train.py` | Écrire la boucle d'entraînement (Adam, `CrossEntropyLoss(ignore_index=0)`, gradient clipping, checkpoints). |
| **5** | `src/engine/` | `evaluate.py` | Évaluer le BiLSTM Filtré sur Dataset A (`test`) et Dataset B (`external_test`) et exporter `eval_summary.json`. |

### Synchronisation
- **Étape 0 (ensemble) :** valider `config.yaml` et les formats d'échange (`.jsonl`, `vocab_*.json`, `lmor.json`).
- **Pendant le dev :** Lot 1 et Lot 2 avancent en parallèle (Lot 2 teste ses modèles avec des tenseurs aléatoires avant que `train.jsonl` et `lmor.json` ne soient générés).
- **Fin de séance :** mettre à jour [PROGRESS.md](PROGRESS.md) pour indiquer ce qui est validé et ce qui reste à faire.

---

## 7. Installation & Guide d'Exécution

Toutes les commandes ci-dessous doivent être exécutées depuis le dossier **`Lemm_BiLSTM/`**.

### 1. Activation de l'environnement virtuel & dépendances
```powershell
# Autoriser l'activation PowerShell pour la session courante et activer le .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& "c:\Users\DELL\Documents\Master\Master_M2I\SEMESTRE 3\Module 4 - Cybersécurité CEH\Projet\llm-jailbreak-detection-benchmark\.venv\Scripts\Activate.ps1"

# Vérifier la configuration et installer les dépendances
python -c "import src.core.config; print('config OK')"
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Préparation des données & construction du lexique $L_{mor}$
```powershell
# Prétraiter Dataset A (UD_Arabic-PADT) et Dataset B (Nemlar)
python -m src.data_pipeline.preprocess --dataset-b nemlar

# Vérifier l'intégrité de test.jsonl (680 phrases, alignement tokens/lemmes)
python -c "import json; lines=[json.loads(l) for l in open('data/processed/test.jsonl', encoding='utf-8')]; assert len(lines)==680 and all(len(x['tokens_norm'])==len(x['lemmas']) and len(x['tokens_norm'])>0 for x in lines); print('test.jsonl OK')"

# Construire vocab_words.json, vocab_lemmas.json et lmor.json (train.jsonl uniquement)
python -m src.morphology.vocab_lexicon
pytest tests/test_data_and_mask.py -v
```

### 3. Entraînement, évaluation & démonstration (Soutenance)
```powershell
# 1. Prouver la fiabilité technique (14/14 tests)
pytest -v

# 2. Afficher le comparatif et les jauges ASCII des 3 corpus
python -m src.engine.evaluate --show-only

# 3. Montrer la désambiguïsation L_mor + gestion des cas OOV (repli)
python -m src.engine.predict --text "ذهب الطالب إلى المدرسة. فالمهندس يطور البرمجيات." --inspect-oov

# 4. Illustrer les écarts de vocalisation sur un corpus externe
python -m src.engine.evaluate --inspect-errors external_test.jsonl --limit-errors 6

# 5. Lancer l'interface graphique (2 onglets : Lemmatiseur + Comparaison & Erreurs)
streamlit run app.py
```

---

## 8. Références & Suivi
- **Auteurs :** **Ayoub** & **Samir**
- **Suivi d'avancement :** consulter [PROGRESS.md](PROGRESS.md) pour l'état des jalons et la passation entre binômes.
- **Documentation de référence :** consulter `../docs/Article.md` et `../docs/Vue_Global.txt`.
