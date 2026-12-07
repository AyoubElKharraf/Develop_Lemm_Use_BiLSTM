# `src/engine/` — Entraînement, Évaluation & Inférence

Ce sous-dossier orchestre l'apprentissage des modèles, le benchmark comparatif et l'utilisation en ligne de commande.

## Fichiers à créer ici
1. **`__init__.py`** : initialise le package Python `src.engine`.
2. **`train.py`** *(Responsable : Ton Collègue — Lot 2)* :
   - Argument CLI `--model [baseline|filtered]`.
   - Optimiseur **Adam** (`lr=0.001`), perte `nn.CrossEntropyLoss(ignore_index=0)` pour ignorer `<PAD>`, *gradient clipping* (`1.0`).
   - Boucle sur `10` époques avec validation sur `dev.jsonl` et sauvegarde du meilleur checkpoint dans `checkpoints/`.
3. **`evaluate.py`** *(Responsable : Ton Collègue — Lot 2)* :
   - Charge les checkpoints `baseline` et `filtered`.
   - Évalue les deux modèles sur `data/processed/test.jsonl` (**Dataset A**) et `data/processed/external_test.jsonl` (**Dataset B**).
   - Calcule : exactitude globale, taux d'erreur, exactitude sur mots ambigus, vitesse (`mots/sec`) et taux de *fallback* OOV.
   - Exporte le résumé dans `reports/eval_summary.json`.
4. **`predict.py`** *(Responsable : Toi — Lot 1)* :
   - Interface CLI (`--text "..." --model [baseline|filtered]`).
   - Normalise la phrase arabe saisie, construit le masque dynamique via `lmor.json`, prédit le lemme le plus probable et affiche un tableau `(mot, lemme vocalisé, probabilité)`.
