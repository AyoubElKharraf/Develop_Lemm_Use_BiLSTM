# `src/models/` — Architecture Neuronale (BiLSTM Filtré)

*(Responsable : Samir — Lot 2)*

Ce sous-dossier contient le modèle PyTorch principal du projet : le **BiLSTM Filtré**.

## Fichiers à créer ici
1. **`__init__.py`** : exporte `BiLSTMFiltered`.
2. **`bilstm_filtered.py`** (`BiLSTMFiltered(nn.Module)`) :
   - Couche `nn.Embedding(vocab_words_size, embed_dim=128, padding_idx=0)`
   - Couche `nn.LSTM(..., hidden_size=128, bidirectional=True, batch_first=True)` -> sortie de dimension `256`
   - `nn.Dropout(0.3)`
   - `nn.Linear(256, vocab_lemmas_size)` -> logits bruts `(B, T, |V_l|)`
   - Prend un paramètre `candidate_mask` de forme `(B, T, |V_l|)` et applique le **Logit Masking** avant le Softmax :
     ```python
     logits = logits.masked_fill(~candidate_mask, -1e9)
     ```
   - Ainsi, après Softmax, tout lemme hors de $L_{mor}$ reçoit une probabilité strictement nulle (`0.0000`).
