# `src/core/` — Configuration & Utilitaires Linguistiques

*(Responsable : Ayoub — Lot 1)*

Ce sous-dossier centralise la configuration globale du projet et les fonctions de normalisation du texte arabe.

## Fichiers à créer ici
1. **`__init__.py`** : initialise le package Python `src.core`.
2. **`config.py`** :
   - Charger `config.yaml` via des `@dataclass` (`ModelConfig`, `TrainingConfig`, `DataConfig`, `PathsConfig`, `ProjectConfig`).
   - Créer automatiquement les dossiers `data/raw`, `data/processed`, `artifacts`, `checkpoints`, `reports`.
   - Fixer les graines aléatoires (`random`, `numpy`, `torch`) pour la reproductibilité et basculer automatiquement `cuda -> cpu` si aucun GPU n'est disponible.
3. **`arabic_utils.py`** :
   - `remove_tashkeel(text)` : supprimer les diacritiques arabes (`\u064B-\u065F`, `\u0670`) et le tatweel (`ـ`).
   - `normalize_arabic(text)` : dé-diacritiser et unifier les formes d'Alif (`أ`, `إ`, `آ` -> `ا`), et gérer les variantes courantes si nécessaire (`ى -> ي`, `ة -> ه` selon le choix retenu entre corpus et analyseur).
