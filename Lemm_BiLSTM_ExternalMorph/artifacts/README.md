# `artifacts/` — Vocabulaires & Lexique Morphologique

Ce dossier contient les ressources figées générées par `src/morphology/vocab_lexicon.py` à partir de `data/processed/train.jsonl` **uniquement**.

## Fichiers à générer ici
1. **`vocab_words.json`** ($V_m$) :
   - Dictionnaire des mots de surface normalisés (`token2id`, `id2token`), incluant `<PAD>` (ID `0`) et `<UNK>` (ID `1`).
2. **`vocab_lemmas.json`** ($V_l$) :
   - Dictionnaire des lemmes cibles vocalisés (`token2id`, `id2token`), incluant `<PAD>` (ID `0`) et `<UNK>` (ID `1`).
3. **`lmor.json`** ($L_{mor}$) :
   - Lexique morphologique hors contexte associant chaque mot normalisé à la liste des IDs de lemmes candidats compatibles dans $V_l$ :
     ```json
     {
       "ذهب": [42, 108, 512]
     }
     ```

## Règle critique
- **Zéro fuite de données (*data leakage*) :** ne jamais inclure de mots ou de paires `(mot, lemme)` issus de `test.jsonl` ou de `external_test.jsonl` lors de la construction de ces fichiers.
