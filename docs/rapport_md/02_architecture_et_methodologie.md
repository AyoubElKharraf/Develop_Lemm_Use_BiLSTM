# 2. Architecture Technique et Méthodologie

## 2.1 Prétraitement et Normalisation du Texte Arabe

Les fonctions linguistiques sont centralisées dans `src/core/arabic_utils.py` afin de garantir une cohérence stricte entre l'entraînement, le lexique $L_{mor}$, l'évaluation et l'inférence :

1. **Suppression des diacritiques et du tatweel (`remove_tashkeel`) :** élimination des voyelles courtes et signes (`\u064B-\u065F`, `\u0670`) ainsi que du caractère d'allongement *tatweel* (`\u0640`).
2. **Unification orthographique (`normalize_arabic`) :** après suppression du *tashkeel*, les variantes d'Alif (`أ`, `إ`, `آ`, `ٱ`) sont unifiées vers l'Alif nu (`ا`). Les formes de surface deviennent ainsi normalisées (`tokens_norm`), tandis que les lemmes cibles (`lemmas`) **conservent leur vocalisation d'origine**.
3. **Filtrage CoNLL-U strict (`src/data_pipeline/preprocess.py`) :** lors de la lecture de `UD_Arabic-PADT`, les lignes d'intervalles multi-mots (Multi-Word Tokens, ex. `4-5`) et les nœuds vides sont exclus (`isinstance(token.get("id"), int)`), afin de ne conserver que les tokens syntaxiques alignés 1-pour-1 avec leur lemme.
4. **Harmonisation des corpus externes (`NEMLAR` et `AlkhalilCorpusLemmas`) :**
   * Pour `NEMLAR` (`.xml`), les entrées non arabes ou de ponctuation (`lemma == "+"` ou `pos == "غير عربية"`) sont filtrées, et les mots sont normalisés via `normalize_arabic()`.
   * Pour `AlkhalilCorpusLemmas` (`.parquet`), les paires `(Sentence, Lemma)` de même longueur de tokens sont extraites et normalisées avec la même fonction.
5. **Tokenisation en inférence (`tokenize_for_inference`) :** dans `predict.py` et `app.py`, la ponctuation arabe et latine collée (`.`, `،`, `؟`, `!`, `;`, `:`, guillemets, parenthèses) est détachée avant normalisation, évitant qu'un mot comme `"يوم."` ou `"المسجد."` ne soit traité à tort comme hors vocabulaire.

---

## 2.2 Construction des Vocabulaires et du Lexique $L_{mor}$ (Zéro Fuite)

Le script `src/morphology/vocab_lexicon.py` lit **exclusivement** `data/processed/train.jsonl` (soit `6 075` phrases de `UD_Arabic-PADT train`) :

* **`vocab_words.json` ($V_m$) :** `20 430` mots de surface normalisés, incluant `<PAD>=0` et `<UNK>=1`.
* **`vocab_lemmas.json` ($V_l$) :** `13 551` lemmes vocalisés cibles, incluant `<PAD>=0` et `<UNK>=1`.
* **`lmor.json` ($L_{mor}$) :** `20 428` entrées associant chaque mot normalisé observé dans `train.jsonl` à la liste triée des identifiants de lemmes candidats valides dans $V_l$. Parmi ces entrées, **`2 213` mots (`10,83 %`) sont ambigus** (plus d'un lemme candidat).

**Garantie zéro fuite de données (*Data Leakage*) :** aucune donnée de `dev.jsonl`, `test.jsonl`, `external_test.jsonl`, `external_test_alkhalil.jsonl` ni `diagnostic_test.jsonl` n'est jamais lue lors de la génération de $V_m$, $V_l$ ou $L_{mor}$ (vérifié par un test unitaire dédié dans `tests/test_data_and_mask.py`).

---

## 2.3 Architecture `BiLSTMFiltered` et Masquage avant Softmax

Le modèle défini dans `src/models/bilstm_filtered.py` suit exactement les hyperparamètres fixés dans `config.yaml` :

1. **Couche d'embedding :** `nn.Embedding(vocab_words_size=20430, embed_dim=128, padding_idx=0)`.
2. **Encodeur contextuel BiLSTM :** `nn.LSTM(input_size=128, hidden_size=128, bidirectional=True, batch_first=True)` avec support de `pack_padded_sequence` / `pad_packed_sequence` via les longueurs réelles `lengths`, produisant une représentation contextuelle de dimension `256`.
3. **Régularisation et projection :** `nn.Dropout(0.3)` suivi d'une couche linéaire `nn.Linear(256, vocab_lemmas_size=13551)` produisant les logits bruts $s_t \in \mathbb{R}^{|V_l|}$.
4. **Logit Masking avant Softmax :** à partir du tenseur booléen `candidate_mask` de forme `(B, T, |V_l|)`, les logits des lemmes absents de $L_{mor}$ sont forcés à `-1e9` (`-1e4` en `float16`) :
   $$s'_{t,j} = \begin{cases} s_{t,j} & \text{si } M_{t,j} = 1 \\ -10^9 & \text{si } M_{t,j} = 0 \end{cases}$$
   Ainsi, après Softmax, toute probabilité hors candidats devient numériquement nulle (`0.0`).

### Sécurité anti-`NaN` (Repli neutre)
Si une position correspond au token `<PAD>` ou à un mot hors lexique $L_{mor}$ (`0` candidat), la ligne entière du masque est basculée à `True` (à la fois dans `LemmaDataset` / `build_candidate_mask` et via `BiLSTMFiltered.ensure_safe_mask()`). Cette double sécurité empêche toute division `0/0 = NaN` dans le Softmax et stabilise le calcul de `CrossEntropyLoss(ignore_index=0)` durant l'entraînement et l'évaluation.

---

## 2.4 Résolution sans Clitiques et `RuntimeMorphResolver`

Pour réduire les replis OOV sans modifier `lmor.json` ni introduire de fuite de données :

1. **Résolution sans proclitiques/enclitiques (`generate_clitic_candidates`, `resolve_lmor_candidates`, `resolve_word_id`) :** lorsqu'un mot normalisé n'est pas trouvé directement dans `lmor.json` (ou `vocab_words.json`), le pipeline teste successivement des variantes obtenues par détachement des proclitiques (`و`, `ف`, `ب`, `ل`, `ك`, `س`, `ال`, `لل`) et enclitiques pronominaux (`ها`, `هم`, `هن`, `كم`, `نا`, `ه`, `ك`) — par exemple `فالمهندس` $\to$ `مهندس` ou `وكتابه` $\to$ `كتاب` — en conservant uniquement les radicaux déjà présents dans `lmor.json` issu de `train.jsonl`.
2. **Analyseur morphologique externe modulaire (`RuntimeMorphResolver`) :** configurable via `config.yaml` (`morphology.use_external_analyzer: false` par défaut). Lorsqu'il est activé, il interroge à la volée un analyseur externe (`CamelMorphAnalyzer` ou `AlKhalilCacheMorphAnalyzer`) pour les mots absents de `lmor.json`, filtre strictement les lemmes retournés sur `vocab_lemmas.json` (compatibilité garantie avec le checkpoint sans réentraînement), met en cache les résultats dans `artifacts/morph_cache.json`, et bascule gracieusement en repli neutre si la dépendance externe est absente.
