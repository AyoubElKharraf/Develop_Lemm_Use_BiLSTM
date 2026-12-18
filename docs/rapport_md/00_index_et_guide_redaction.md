# Index et Guide de Rédaction — Rapport de Projet Master M2I

**Titre du projet :** Lemmatisation Arabe Contextuelle par BiLSTM avec Couche de Filtrage Morphologique  
**Formation :** Master Ingénierie Informatique (M2I) — Faculté des Sciences d'Oujda, Université Mohammed Premier (UMP)  
**Module :** Application de l'apprentissage profond au Traitement Automatique du Langage Naturel (TALN)  
**Encadrement :** Pr. Azzeddine Mazroui  
**Binôme :** Ayoub & Samir  

---

## 1. Table des matières des fichiers générés

| Fichier | Contenu principal | Chapitre cible du rapport |
| :--- | :--- | :--- |
| [`01_introduction_et_cadrage.md`](01_introduction_et_cadrage.md) | Contexte TAL arabe, problématique de l'ambiguïté morphologique, objectifs, périmètre et répartition du travail entre binômes | **Chapitre 1 : Introduction & Cadrage** |
| [`02_architecture_et_methodologie.md`](02_architecture_et_methodologie.md) | Prétraitement arabe, construction sans fuite de $V_m$, $V_l$, $L_{mor}$, architecture `BiLSTMFiltered`, masquage `-1e9`, repli anti-`NaN` et `RuntimeMorphResolver` | **Chapitre 2 : Architecture & Méthodologie** |
| [`03_experimentations_et_resultats.md`](03_experimentations_et_resultats.md) | Protocole multi-corpus, métriques, résultats chiffrés (`reports/eval_summary.json`), gains avant/après résolution des clitiques, analyse intra vs hors-corpus | **Chapitre 3 : Expérimentations & Résultats** |
| [`04_contraintes_decisions_et_analyse_erreurs.md`](04_contraintes_decisions_et_analyse_erreurs.md) | Contraintes techniques/linguistiques, décisions retenues et écartées, analyse des erreurs et cas `OOV (repli)` via `--inspect-oov` et `--inspect-errors` | **Chapitre 4 : Contraintes, Décisions & Analyse d'Erreurs** |
| [`05_validation_perspectives_et_conclusion.md`](05_validation_perspectives_et_conclusion.md) | Bilan de validation (`pytest` 14/14, intégrité des artefacts), perspectives (`CAMeL Tools` / `AlKhalil`, `Char-CNN/BiLSTM`, réentraînement) et conclusion | **Chapitre 5 : Validation, Perspectives & Conclusion** |

---

## 2. Checklist des points à fusionner avec Samir avant remise

Les sections suivantes comportent des balises `[À COMPLÉTER AVEC LE BINÔME — ...]` là où les choix détaillés ou notes personnelles de Samir ne figurent pas explicitement dans les fichiers du dépôt :

- [ ] **Volet Samir (`src/models/bilstm_filtered.py`, `train.py`, `evaluate.py`, `app.py`) :** préciser les choix de conception, le temps d'entraînement exact sur sa machine et l'historique éventuel d'essais d'hyperparamètres (`01_introduction_et_cadrage.md`).
- [ ] **Choix visuels de `app.py` :** compléter si Samir a suivi des maquettes ou critères ergonomiques particuliers pour l'interface Streamlit initiale (`01_introduction_et_cadrage.md`).
- [ ] **Annexes / Captures d'écran :** ajouter des captures de `streamlit run dashboard_app.py` (comparaison Baseline vs CAMeL Tools), `streamlit run app.py` et de la sortie CLI (`evaluate.py --show-only`, `predict.py --inspect-oov`).
- [ ] **Relecture bibliographique :** `[À VÉRIFIER / À COMPLÉTER]` insérer les références académiques exactes du cours (ex. Belayachi & Mazroui, 2026 ; Universal Dependencies `UD_Arabic-PADT` ; `NEMLAR` ; `AlkhalilCorpusLemmas`).
