# `src/engine/` — Entraînement, Évaluation & Inférence

Ce sous-dossier orchestre l'apprentissage des modèles, le benchmark comparatif et l'utilisation en ligne de commande.

## Fichiers à créer ici
1. **`__init__.py`** : initialise le package Python `src.engine`.
2. **`train.py`** *(Responsable : Samir — Lot 2)* :
   - Optimiseur **Adam** (`lr=0.001`), perte `nn.CrossEntropyLoss(ignore_index=0)` pour ignorer `<PAD>`, *gradient clipping* (`1.0`).
   - Boucle sur `10` époques avec validation sur `dev.jsonl` et sauvegarde du meilleur checkpoint dans `checkpoints/bilstm_filtered.pt`.
3. **`evaluate.py`** *(Responsable : Samir — Lot 2)* :
   - Charge le checkpoint `bilstm_filtered.pt`.
   - Évalue le **BiLSTM Filtré** sur `test.jsonl` (**Dataset A**), `external_test.jsonl` (**NEMLAR**) et `external_test_alkhalil.jsonl` (**AlKhalil**).
   - Calcule : exactitude stricte, exactitude normalisée hors *tashkeel* (`normalized_accuracy`), taux d'erreur, exactitude sur mots ambigus, vitesse (`mots/sec`) et taux de *fallback* OOV.
   - Exporte le résumé dans `reports/eval_summary.json`, affiche le comparatif + barres ASCII (`--show-only`) et permet l'inspection rapide d'erreurs sur échantillon (`--inspect-errors`).
4. **`predict.py`** *(Responsable : Ayoub — Lot 1)* :
   - Interface CLI (`--text "..."`, `--inspect-oov`).
   - Détache la ponctuation et normalise la phrase arabe saisie, construit le masque dynamique via `lmor.json` (+ repli clitiques/anti-`NaN`), prédit le lemme le plus probable et affiche `(mot, lemme vocalisé, probabilité)` ainsi que le statut `L_mor` / `OOV (repli)`.
