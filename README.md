# Lemmatisation Arabe par BiLSTM avec Couche de Filtrage Morphologique

Dépôt du projet de **Master M2I** (module *Application de l'apprentissage profond au NLP*), portant sur la lemmatisation arabe par **BiLSTM Filtré**.

**Réalisé par :** **Ayoub** (Lot 1 : Données, Morphologie & Inférence) & **Samir** (Lot 2 : Modèles BiLSTM, Dataset PyTorch, Entraînement & Évaluation).

L'objectif est de développer et évaluer un **BiLSTM Filtré** (masquage des logits hors lexique morphologique $L_{mor}$ à `-1e9` avant Softmax) sur l'arabe standard moderne non vocalisé : entraînement sur **UD_Arabic-PADT** (Dataset A) et test externe indépendant sur **NEMLAR / Alkhalil** (Dataset B).

---

## Organisation du dépôt

```text
Projet/
├── README.md                  # Ce fichier (vue d'ensemble du dépôt)
├── COMMANDES_EXECUTION.md     # Guide pas à pas des commandes d'exécution (de A à Z)
├── dashboard_app.py           # Interface Streamlit unifiée (Baseline vs ExternalMorph CAMeL Tools)
├── .gitignore                 # Exclut Dataset/, artefacts générés, checkpoints et caches Python
│
├── Lemm_BiLSTM/               # Version Baseline (L_mor issu de PADT train + repli clitiques)
│   ├── README.md              # Documentation technique complète, diagrammes & répartition en binôme
│   ├── PROGRESS.md            # Suivi d'avancement & résultats Baseline
│   ├── config.yaml            # Hyperparamètres, chemins & use_external_analyzer: false
│   ├── requirements.txt       # Dépendances Python
│   ├── app.py                 # Interface web Streamlit (Baseline)
│   ├── src/                   # Modules (core, data_pipeline, morphology, models, engine)
│   └── tests/                 # Tests unitaires (pytest — 14/14)
│
├── Lemm_BiLSTM_ExternalMorph/ # Version enrichie avec analyseur morphologique CAMeL Tools (calima-msa-r13)
│   ├── config.yaml            # use_external_analyzer: true (filtrage strict sur V_l, zéro fuite)
│   ├── PROGRESS.md            # Résultats comparatifs avec CAMeL Tools
│   └── ...                    # Même architecture modulaire + morph_cache.json
│
├── docs/                      # Ressources théoriques, notes & chapitres du rapport
│   ├── Article.md
│   ├── Vue_Global.txt
│   └── rapport_md/            # Base structurée (.md) pour la rédaction du rapport Master M2I
│
└── Dataset/                   # (Local uniquement — ignoré par Git)
    ├── UD_Arabic-PADT-master/ # Dataset A : train / dev / test (CoNLL-U)
    ├── AlkhalilCorpusLemmas/  # Dataset B1 : corpus lemmatisé (Parquet)
    └── Nemlar/                # Dataset B2 : test externe indépendant (XML)
```

---

## Vue globale du flux de travail

```mermaid
flowchart LR
    D1["Dataset A : UD_Arabic-PADT"] --> P["Prétraitement & Lexique L_mor\n(train uniquement, zéro fuite)"]
    P --> M2["BiLSTM Filtré (-1e9 avant Softmax)\n+ Repli clitiques & anti-NaN"]
    M2 --> E["Évaluation 3 Corpus\n(PADT, NEMLAR, AlKhalil)"]
    M2 --> UI["Inférence CLI (predict.py)\n& Interface Web (app.py)"]
```

---

## Démarrage rapide

1. **Suivre le guide pas à pas (de A à Z) :** [`COMMANDES_EXECUTION.md`](COMMANDES_EXECUTION.md)
2. **Lancer le tableau de bord comparatif unifié (Baseline vs CAMeL Tools) :**
   ```powershell
   streamlit run dashboard_app.py
   ```
3. **Consulter la documentation détaillée et le suivi :**
   - Guide technique & diagrammes : [`Lemm_BiLSTM/README.md`](Lemm_BiLSTM/README.md)
   - Suivi & résultats Baseline : [`Lemm_BiLSTM/PROGRESS.md`](Lemm_BiLSTM/PROGRESS.md)
   - Suivi & résultats CAMeL Tools : [`Lemm_BiLSTM_ExternalMorph/PROGRESS.md`](Lemm_BiLSTM_ExternalMorph/PROGRESS.md)
   - Base du rapport Master M2I : [`docs/rapport_md/00_index_et_guide_redaction.md`](docs/rapport_md/00_index_et_guide_redaction.md)
3. **Note sur `Dataset/` :** le dossier `Dataset/` est volontairement exclu de Git (taille et licences). `UD_Arabic-PADT` peut être téléchargé automatiquement via `python -m src.data_pipeline.download_data` depuis `Lemm_BiLSTM/`.

