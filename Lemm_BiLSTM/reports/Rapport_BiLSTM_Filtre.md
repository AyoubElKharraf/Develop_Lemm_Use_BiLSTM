# Rapport Technique — Lemmatiseur Arabe par BiLSTM Filtré

**Université Mohammed Premier (UMP) — Faculté des Sciences d'Oujda — Master M2I**  
**Module :** Traitement Automatique du Langage Naturel (TALN) — Pr. Azzeddine Mazroui  
**Préparé par :** Samir Ouhmmou & Ayoub El Kharraf  
**Date :** Décembre 2026

---

## 1. Problématique
En arabe standard moderne non vocalisé (absence de *tashkeel*), une même forme de surface peut renvoyer à plusieurs lemmes selon le contexte syntaxique. Le **BiLSTM Filtré** couple un encodeur bidirectionnel contextuel avec un lexique morphologique hors contexte $L_{mor}$ pour contraindre la sortie : les logits des lemmes impossibles reçoivent `-1e9` avant le Softmax, forçant leur probabilité à `0.0`.

## 2. Datasets Utilisés
| Corpus / Split | Rôle | Phrases | Tokens bruts | Tokens évalués (≤57) | Ambigus (%) | Fallback OOV (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `UD_Arabic-PADT` (`train`) | Entraînement + $V_m, V_l, L_{mor}$ | 6 075 | 223 732 | 197 783 | 41,26 % | 0,00 % |
| `UD_Arabic-PADT` (`dev`) | Validation & sélection checkpoint | 909 | 30 180 | 28 764 | 39,76 % | 6,77 % |
| `UD_Arabic-PADT` (`test`) | Évaluation interne (Dataset A) | 680 | 28 244 | 23 262 | 40,27 % | 5,58 % |
| `AlkhalilCorpusLemmas` | Test externe indépendant (Dataset B) | 117 710 | 900 946 | 900 946 | 19,28 % | 35,35 % |

## 3. Prétraitement & Pipeline
1. **Normalisation (`src/core/arabic_utils.py`) :** suppression du *tashkeel* et du *tatweel*, unification des Alifs (`أ إ آ ٱ -> ا`).
2. **Parsing CoNLL-U (`src/data_pipeline/preprocess.py`) :** filtrage strict des MWT (`4-5`) via `isinstance(token["id"], int)` et conservation des lemmes vocalisés ; extraction Parquet pour `AlkhalilCorpusLemmas`.
3. **Vocabulaires & $L_{mor}$ (`src/morphology/vocab_lexicon.py`) :** construits sur `train.jsonl` uniquement (`|V_m| = 20 430`, `|V_l| = 13 551`, `|L_mor| = 20 428`, dont `2 213` entrées ambiguës soit `10,83 %`).
4. **Dataset 3D & Repli anti-NaN (`src/data_pipeline/dataset.py`) :** si un mot est OOV (0 candidat) ou `<PAD>`, toute la ligne de `candidate_mask` passe à `True`.

## 4. Schéma du BiLSTM Filtré
```mermaid
flowchart LR
    X["input_ids (B, T)"] --> EMB["Embedding (128, pad=0)"]
    EMB --> FWD["LSTM Avant (128)"]
    EMB --> BWD["LSTM Arrière (128)"]
    FWD --> CAT["Concat (B, T, 256) + Dropout (0.3)"]
    BWD --> CAT
    CAT --> LIN["Linear (256 -> |V_l|=13 551)"]
    LM["lmor.json -> safe_mask (anti-NaN)"] --> MASK["Logit Masking (-1e9 avant Softmax)"]
    LIN --> MASK
    MASK --> SOFT["Softmax -> Lemme vocalisé"]
```

## 5. Métriques d'Entraînement (`checkpoints/bilstm_filtered.pt`)
| Époque | Train Loss | Train Accuracy | Dev Loss | Dev Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.1217 | 95.29 % | 8,413,294.6 | 89.85 % |
| 2 | 0.0811 | 96.89 % | 8,413,294.6 | 90.10 % |
| 3 | 0.0634 | 97.69 % | 8,413,294.6 | 90.14 % |

- **Meilleur checkpoint :** époque 3 (`dev_acc = 90.14 %`).
- **Tests unitaires :** `pytest tests/test_data_and_mask.py tests/test_models.py -v` → **10/10 passés**.
- **Interface utilisateur :** `Lemm_BiLSTM/app.py` (Streamlit, titre centré « Lemmatiseur », saisie RTL et tableur exportable).

## 6. Résultats d'Évaluation (`reports/eval_summary.json`)
| Métrique | Dataset A (`UD_Arabic-PADT`) | Dataset B (`AlkhalilCorpusLemmas`) |
| :--- | :---: | :---: |
| Exactitude globale | **91.02 %** | **31.18 %** |
| Taux d'erreur | 8.98 % | 68.82 % |
| Exactitude mots ambigus | **93.36 %** | **44.90 %** |
| Taux de repli OOV | 5.58 % | 35.35 % |
| Vitesse CPU (mots/s) | 7843.70 | 3488.33 |

**Analyse de l'écart sur Alkhalil :** l'absence de segmentation des clitiques dans `AlkhalilCorpusLemmas` (35,35 % OOV) et la notation systématique du *sukun* dans ses lemmes limitent le recouvrement exact avec `vocab_lemmas.json` à **45,02 %**.

## 7. Conclusion & Bibliographie
Le **BiLSTM Filtré** atteint **91,02 %** d'exactitude globale (**93,36 %** sur les mots ambigus) sur Dataset A et démontre l'importance cruciale de l'harmonisation des conventions morphologiques lors de l'évaluation inter-corpus.

1. Belayachi, N., & Mazroui, A. (2026). *Supports de cours sur la lemmatisation arabe par BiLSTM filtré*. Master M2I, Faculté des Sciences d'Oujda (UMP).
2. Boudchiche, M., Mazroui, A., et al. (2017). *AlKhalil Morpho Sys 2*. JKSUCIS.
3. Oujda NLP Team (2026). *AlkhalilCorpusLemmas* (`oujda-nlp-team/AlkhalilCorpusLemmas`, Hugging Face).
4. Universal Dependencies. *UD_Arabic-PADT*.
5. Obeid, O., Habash, N., et al. (2020). *CAMeL Tools*. LREC.
6. Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation.
7. Paszke, A., et al. (2019). *PyTorch*. NeurIPS.
