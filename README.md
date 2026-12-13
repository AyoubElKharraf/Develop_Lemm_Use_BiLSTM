# Lemmatisation Arabe par BiLSTM avec Couche de Filtrage Morphologique

Dépôt du projet de **Master M2I** (module *Application de l'apprentissage profond au NLP*), portant sur la lemmatisation arabe par **BiLSTM Filtré**.

**Réalisé par :** **Ayoub** (Lot 1 : Données, Morphologie & Inférence) & **Samir** (Lot 2 : Modèles BiLSTM, Dataset PyTorch, Entraînement & Évaluation).

L'objectif est de développer et évaluer un **BiLSTM Filtré** (masquage des logits hors lexique morphologique $L_{mor}$ à `-1e9` avant Softmax) sur l'arabe standard moderne non vocalisé : entraînement sur **UD_Arabic-PADT** (Dataset A) et test externe indépendant sur **NEMLAR / Alkhalil** (Dataset B).

---

## Organisation du dépôt

```text
Projet/
├── README.md                  # Ce fichier (vue d'ensemble du dépôt)
├── .gitignore                 # Exclut Dataset/, artefacts générés, checkpoints et caches Python
│
├── Lemm_BiLSTM/               # Code source, configuration, tests et suivi du projet
│   ├── README.md              # Documentation technique complète, diagrammes & répartition en binôme
│   ├── PROGRESS.md            # Suivi d'avancement par checklist & passation (binôme / agents)
│   ├── config.yaml            # Hyperparamètres & chemins
│   ├── requirements.txt       # Dépendances Python
│   ├── src/                   # Modules (core, data_pipeline, morphology, models, engine)
│   └── tests/                 # Tests unitaires (pytest)
│
├── docs/                      # Ressources théoriques, notes de réunion & article de référence
│   ├── Article.md
│   └── Vue_Global.txt
│
└── Dataset/                   # (Local uniquement — ignoré par Git)
    ├── UD_Arabic-PADT-master/ # Dataset A : train / dev / test (CoNLL-U)
    ├── AlkhalilCorpusLemmas/  # Dataset B1 : corpus lemmatisé / benchmark
    └── Nemlar/                # Dataset B2 : test externe indépendant
```

---

## Vue globale du flux de travail

```mermaid
flowchart LR
    D1["Dataset A : UD_Arabic-PADT"] --> P["Prétraitement & Lexique L_mor\n(Lemm_BiLSTM/src/data_pipeline & morphology)"]
    P --> M2["BiLSTM Filtré (-1e9 avant Softmax)"]
    M2 --> E["Évaluation (Dataset A test + Dataset B externe)"]
```

---

## Démarrage rapide

1. **Installer les dépendances :**
   ```bash
   cd Lemm_BiLSTM
   pip install -r requirements.txt
   ```
2. **Consulter la documentation détaillée et la répartition des tâches :**
   - Guide complet & diagrammes : [`Lemm_BiLSTM/README.md`](Lemm_BiLSTM/README.md)
   - Suivi d'avancement & passation : [`Lemm_BiLSTM/PROGRESS.md`](Lemm_BiLSTM/PROGRESS.md)
3. **Note sur `Dataset/` :** le dossier `Dataset/` est volontairement exclu de Git (taille et licences). `UD_Arabic-PADT` peut être téléchargé automatiquement via `python -m src.data_pipeline.download_data` depuis `Lemm_BiLSTM/`.

### Commandes : 
>(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; (& "c:\Users\DELL\Documents\Master\Master_M2I\SEMESTRE 3\Module 4 - Cybersécurité CEH\Projet\llm-jailbreak-detection-benchmark\.venv\Scripts\Activate.ps1")

(.venv)>python -c "import src.core.config; print('config OK')"

(.venv)>python -m pip install --upgrade pip

(.venv)>pip install -r requirements.txt

(.venv)>python -m src.data_pipeline.preprocess --dataset-b nemlar

(.venv)>python -c "import json; lines=[json.loads(l) for l in open('data/processed/test.jsonl', encoding='utf-8')]; assert len(lines)==680 and all(len(x['tokens_norm'])==len(x['lemmas']) and len(x['tokens_norm'])>0 for x in lines); print('test.jsonl OK')"

(.venv)>python -m src.morphology.vocab_lexicon

(.venv)>pytest tests/test_data_and_mask.py -v