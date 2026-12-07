# Lemmatisation Arabe par BiLSTM avec Couche de Filtrage Morphologique

Dépôt du projet de **Master M2I** (Faculté des Sciences d'Oujda — UMP, module *Application de l'apprentissage profond au NLP*, Pr. Azzeddine Mazroui), basé sur l'approche de **Belayachi & Mazroui (2026)**.

**Réalisé par :** **Ayoub** (Lot 1 : Données, Morphologie & Inférence) & **Samir** (Lot 2 : Modèles BiLSTM, Dataset PyTorch, Entraînement & Évaluation).

L'objectif est de comparer un **BiLSTM Baseline** (prédiction sur tout le vocabulaire des lemmes $V_l$) et un **BiLSTM Filtré** (masquage des logits hors lexique morphologique $L_{mor}$ à `-1e9` avant Softmax) sur l'arabe standard moderne non vocalisé.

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
    P --> M1["BiLSTM Baseline"]
    P --> M2["BiLSTM Filtré (-1e9 avant Softmax)"]
    M1 --> E["Évaluation Comparative\n(Dataset A test + Dataset B externe)"]
    M2 --> E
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
