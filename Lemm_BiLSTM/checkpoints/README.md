# `checkpoints/` — Poids des Modèles Entraînés

Ce dossier stocke les meilleurs modèles sauvegardés durant l'entraînement par `src/engine/train.py` (selon la meilleure exactitude sur `dev.jsonl`).

## Fichiers à générer ici
1. **`bilstm_baseline.pt`** :
   - Poids (`state_dict`) et métadonnées du meilleur modèle **BiLSTM Baseline**.
2. **`bilstm_filtered.pt`** :
   - Poids (`state_dict`) et métadonnées du meilleur modèle **BiLSTM Filtré**.
