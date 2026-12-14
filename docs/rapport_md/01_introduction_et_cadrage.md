# 1. Introduction et Cadrage du Projet

## 1.1 Contexte du Traitement Automatique du Langage Arabe (TAL)

En arabe standard moderne (MSA), les textes courants — presse, littérature, web — sont majoritairement **non vocalisés** (absence des signes diacritiques courts ou *tashkeel*). Or, l'arabe est une langue morphologiquement riche et agglutinante :

* Un même mot de surface non vocalisé peut correspondre à **plusieurs lemmes candidats** et plusieurs catégories grammaticales selon le contexte syntaxique (ex. `ذهب` peut correspondre au verbe `ذَهَب` « partir » ou au nom `ذَهَب` / `ذِهَاب` « or » / « départ »).
* Les proclitiques (conjonctions et prépositions `و`, `ف`, `ب`, `ل`, `ك`, `س`, article `ال`) et les enclitiques pronominaux (`ه`, `ها`, `هم`, `هن`, `ك`, `كم`, `نا`) s'attachent directement au radical, multipliant les formes de surface possibles.

Dans ce contexte, un modèle purement séquentiel (tel qu'un BiLSTM classique) projetant directement sur l'ensemble du vocabulaire de lemmes $V_l$ risque d'attribuer une probabilité non nulle à des lemmes morphologiquement impossibles pour le mot d'entrée.

---

## 1.2 Problématique et Objectifs du Projet

L'objectif du projet est de concevoir, implémenter et évaluer un **lemmatiseur arabe par BiLSTM filtré** (*Filtered BiLSTM*) reposant sur le couplage entre :

1. **Un réseau neuronal contextuel bidirectionnel (`BiLSTM`)** capable de désambiguïser le mot dans sa phrase.
2. **Un lexique morphologique hors contexte $L_{mor}$** qui restreint l'espace de prédiction aux seuls lemmes morphologiquement compatibles avant la couche Softmax.

Conformément aux orientations pédagogiques validées pour ce projet :
* **Focus exclusif sur le BiLSTM filtré :** l'effort porte intégralement sur l'architecture filtrée et sa robustesse numérique (masquage déterministe + sécurité anti-`NaN`).
* **Protocole d'évaluation multi-corpus sans fuite de données :**
  * **Dataset A (`UD_Arabic-PADT`) :** utilisé pour construire les vocabulaires ($V_m$, $V_l$) et le lexique $L_{mor}$ (à partir de `train` uniquement), entraîner le modèle (`train`), sélectionner le meilleur checkpoint (`dev`) et mesurer les performances intra-domaine (`test`).
  * **Datasets B (`NEMLAR` et `AlkhalilCorpusLemmas`) :** utilisés exclusivement comme **jeux de test externes indépendants** afin d'évaluer la généralisation hors corpus sans aucun réentraînement ni fuite dans $L_{mor}$.

---

## 1.3 Périmètre Technique et Répartition du Cycle de Vie

Le projet a été structuré de façon modulaire dans `Lemm_BiLSTM/` avec une séparation claire en deux lots complémentaires documentée dans `Lemm_BiLSTM/PROGRESS.md` :

### Volet 1 — Données, Morphologie, Dataset PyTorch, Inférence & Outillage (Ayoub)
* **Configuration & normalisation (`src/core/`) :** chargement validé de `config.yaml` (`ModelConfig`, `TrainingConfig`, `DataConfig`, `PathsConfig`, `MorphologyConfig`), reproductibilité (`seed=42`), bascule automatique `cuda -> cpu`, suppression du *tashkeel*/*tatweel*, unification des *alifs*, séparation de la ponctuation en inférence (`tokenize_for_inference`) et génération de candidats sans proclitiques/enclitiques (`generate_clitic_candidates`).
* **Acquisition & prétraitement (`src/data_pipeline/download_data.py`, `preprocess.py`) :** extraction CoNLL-U de `UD_Arabic-PADT` avec filtrage strict des intervalles multi-mots (`4-5`), et conversion homogène des corpus externes `NEMLAR` (XML) et `AlkhalilCorpusLemmas` (Parquet) vers JSONL.
* **Morphologie & lexique (`src/morphology/`) :** construction de `vocab_words.json` ($V_m$), `vocab_lemmas.json` ($V_l$) et `lmor.json` ($L_{mor}$) exclusivement depuis `train.jsonl` (zéro fuite), ainsi que le résolveur modulaire `RuntimeMorphResolver` (cache local + filtrage strict sur $V_l$ + repli gracieux si `camel-tools` absent).
* **Dataset PyTorch & masquage (`src/data_pipeline/dataset.py`, repris du Lot 2) :** encodage des séquences, padding (`max_seq_len=57`), construction du masque booléen 3D `(B, T, |V_l|)` avec repli anti-`NaN` et résolution sans proclitiques/enclitiques (`resolve_lmor_candidates`, `resolve_word_id`).
* **Inférence CLI, évaluation avancée & tests :** `src/engine/predict.py` (mode `--inspect-oov`), ajout de `normalized_accuracy`, `--show-only` (barres ASCII) et `--inspect-errors` dans `evaluate.py`, ajout des onglets de comparaison et d'inspection d'erreurs dans `app.py`, suite `tests/test_data_and_mask.py` (`8/8` tests), et gel final des artefacts.

### Volet 2 — Modélisation Neuronale, Entraînement, Évaluation & Base UI (Samir)
* **Architecture neuronale (`src/models/bilstm_filtered.py`) :** implémentation de `BiLSTMFiltered` (`Embedding(128)` $\to$ `BiLSTM(128x2=256)` avec `pack_padded_sequence` $\to$ `Dropout(0.3)` $\to$ `Linear(|V_l|)`) et masquage des logits (`ensure_safe_mask` + `-1e9`).
* **Entraînement (`src/engine/train.py`) :** boucle d'optimisation Adam (`lr=0.001`), perte `CrossEntropyLoss(ignore_index=0)`, *gradient clipping* (`1.0`), validation sur `dev.jsonl` et sauvegarde de `checkpoints/bilstm_filtered.pt`.
* **Socle d'évaluation & tests (`src/engine/evaluate.py`, `tests/test_models.py`) :** calcul des métriques globales, sur mots ambigus, taux de fallback OOV et débit en mots/s ; export dans `reports/eval_summary.json` ; tests unitaires modèles (`6/6` tests incluant l'extension d'inspection).
* **Base de l'interface web (`app.py`) :** création de l'application Streamlit initiale pour la démonstration interactive.

> `[À COMPLÉTER AVEC LE BINÔME — Préciser ici les détails spécifiques du travail de Samir : machine utilisée lors de son entraînement initial, durée d'exécution de son côté, et remarques éventuelles sur la conception initiale de train.py / app.py.]`
