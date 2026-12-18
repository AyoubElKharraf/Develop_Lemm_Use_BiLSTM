# `data/` — Données Brutes & Prétraitées

Ce dossier stocke les données utilisées par le pipeline (générées automatiquement par vos scripts de `src/data_pipeline/`).

## À créer / générer ici
1. **`raw/`** :
   - Copier ou télécharger les fichiers CoNLL-U de **UD_Arabic-PADT** (déjà disponibles dans `../../Dataset/UD_Arabic-PADT-master/`) :
     - `ar_padt-ud-train.conllu`
     - `ar_padt-ud-dev.conllu`
     - `ar_padt-ud-test.conllu`
2. **`processed/`** :
   - Générer les séquences nettoyées au format **JSONL** (une phrase JSON par ligne avec `tokens_norm` et `lemmas`) :
     - `train.jsonl` (Dataset A — entraînement)
     - `dev.jsonl` (Dataset A — validation)
     - `test.jsonl` (Dataset A — test interne)
     - `external_test.jsonl` (Dataset B2 — NEMLAR, test externe indépendant)
     - `external_test_alkhalil.jsonl` (Dataset B1 — AlKhalilCorpusLemmas, test externe indépendant)
     - `diagnostic_test.jsonl` (jeu diagnostique ciblé de 8 phrases)

## Règles clés
- **Filtrage MWT :** ignorer les lignes d'intervalle multi-mots (ex. `4-5`) dans les fichiers `.conllu`.
- **Normalisation :** dé-diacritiser et normaliser les formes d'entrée (`tokens_norm`), mais **conserver la vocalisation** des lemmes cibles (`lemmas`).
