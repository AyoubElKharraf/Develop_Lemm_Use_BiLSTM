# `reports/` — Rapports & Résultats Comparatifs

Ce dossier reçoit les résultats quantitatifs produits par `src/engine/evaluate.py` pour comparer le **BiLSTM Baseline** et le **BiLSTM Filtré**.

## Fichier à générer ici
- **`eval_summary.json`** : doit contenir les métriques mesurées séparément sur le **Dataset A** (`test.jsonl`) et le **Dataset B** (`external_test.jsonl`) :
  - `accuracy` (exactitude globale) et `error_rate` (`1 - accuracy`)
  - `ambiguous_accuracy` (exactitude sur les mots ayant > 1 lemme candidat dans $L_{mor}$)
  - `words_per_sec` (vitesse d'analyse en mots/seconde)
  - `fallback_rate` (taux de mots OOV sans candidat dans $L_{mor}$)
