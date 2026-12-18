# 5. Validation, Perspectives et Conclusion

## 5.1 Bilan de Validation Technique

Avant le gel final du dépôt pour la remise et la soutenance, l'ensemble des vérifications automatiques et manuelles a été validé :

* **Suite de tests unitaires (`pytest -v`) :** **`14/14` tests passés (`4,65s` à `5,93s`)**, couvrant :
  * *Lot 1 & Données (`test_data_and_mask.py`, 8/8) :* suppression du *tashkeel*, unification des *alifs*, filtrage MWT CoNLL-U, non-fuite de `lmor.json`, masque 3D + repli anti-`NaN`, résolution clitique, tokenisation ponctuation/enclitiques, et `RuntimeMorphResolver` (filtrage sur $V_l$, cache, repli gracieux).
  * *Lot 2 & Modèles (`test_models.py`, 6/6) :* dimensions de sortie et longueurs `BiLSTMFiltered`, probabilités strictement nulles hors masque (`0.0`), rétropropagation sans `NaN`/`inf`, compatibilité `predict_sentence`, pipeline bout-en-bout `train -> evaluate`, et inspection détaillée (`predict_sentence_detailed`, `inspect_split_errors`).
* **Intégrité des artefacts gelés :** aucune modification ni fuite sur `checkpoints/bilstm_filtered.pt`, `reports/eval_summary.json`, `data/processed/train.jsonl` et `artifacts/{vocab_words,vocab_lemmas,lmor}.json`.
* **Outils de démonstration :** CLI (`evaluate.py --show-only`, `evaluate.py --inspect-errors`, `predict.py --inspect-oov`), application web par variante (`app.py`) et tableau de bord unifié (`dashboard_app.py`) comparant **Baseline** vs **ExternalMorph (`CAMeL Tools`)** opérationnels.

---

## 5.2 Perspectives d'Amélioration

Trois axes d'évolution se dégagent directement des limites mesurées :

1. **Extension de l'analyseur morphologique externe (validée expérimentalement dans `Lemm_BiLSTM_ExternalMorph/`) :** l'activation de `CAMeL Tools` (`calima-msa-r13`) dans `RuntimeMorphResolver` a déjà démontré une division par 3 du fallback OOV sur les corpus externes (`18–20 % -> 5,86–5,88 %`) et un gain jusqu'à `+12,15 pts` en exactitude normalisée. L'étape suivante consiste à intégrer un dictionnaire `AlKhalil Morpho Sys 2` complet ou à réentraîner avec ce lexique enrichi.
2. **Encodage sous-lexical par caractères (`Char-CNN` / `Char-BiLSTM`) :** enrichir la couche d'entrée du modèle avec une représentation morphologique au niveau des caractères, permettant d'extraire la racine et le schème des mots absents de $V_m$ au lieu de les projeter vers un unique vecteur `<UNK>`.
3. **Réentraînement et harmonisation des conventions de vocalisation :** entraîner le modèle sur un lexique élargi avec une convention unifiée (avec ou sans *sukun* / voyelle finale verbale) afin de réduire l'écart entre exactitude stricte et exactitude normalisée lors du transfert inter-corpus.

---

## 5.3 Conclusion Générale

Ce projet a permis de concevoir, implémenter et évaluer de bout en bout un **lemmatiseur arabe contextuel par BiLSTM filtré**, en respectant une méthodologie scientifique rigoureuse (séparation stricte entraînement/test, zéro fuite de données, reproductibilité et tests automatisés).

Les résultats expérimentaux confirment la pertinence du **masquage morphologique avant Softmax** : sur `UD_Arabic-PADT`, le système atteint **`91,48 %`** d'exactitude globale et **`93,18 %`** sur les mots ambigus, avec un repli anti-`NaN` garantissant une stabilité numérique totale. L'évaluation indépendante sur **`AlKhalilCorpusLemmas`** et **`NEMLAR`**, enrichie par la résolution sans clitiques et la métrique d'exactitude normalisée (**`75,53 %`** et **`72,16 %`**), met en lumière à la fois la capacité de généralisation du modèle et les défis propres au transfert inter-corpus en TAL arabe.
