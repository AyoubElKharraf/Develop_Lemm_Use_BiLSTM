# `reports/` — Rapports & Résultats Comparatifs

Ce dossier reçoit les résultats quantitatifs produits par `src/engine/evaluate.py` pour le **BiLSTM Filtré**.

## Fichier à générer ici
- **`eval_summary.json`** : contient les métriques mesurées séparément sur **Dataset A** (`test.jsonl`), **Dataset B1/B2** (`external_test.jsonl` NEMLAR & `external_test_alkhalil.jsonl` AlKhalil) :
  - `accuracy` (exactitude stricte), `normalized_accuracy` (hors *tashkeel*) et `error_rate` (`1 - accuracy`)
  - `ambiguous_accuracy` (exactitude sur les mots ayant > 1 lemme candidat dans $L_{mor}$)
  - `words_per_sec` (vitesse d'analyse en mots/seconde)
  - `fallback_rate` (taux de mots OOV sans candidat dans $L_{mor}$)
