"""Architecture BiLSTM filtrée avec masquage déterministe des logits avant Softmax.

Liaison projet :
  - Reçoit les tenseurs `(word_ids, candidate_mask, lengths)` produits par
    `src/data_pipeline/dataset.py` (ou `predict.py` / `app.py`).
  - Entraînée par `src/engine/train.py` -> checkpoint `checkpoints/bilstm_filtered.pt`.
  - Évaluée par `src/engine/evaluate.py` et interrogée en inférence par `predict.py` / `app.py`.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTMFiltered(nn.Module):
    """BiLSTM contextuel couplé à un filtrage morphologique sur les logits.

    Architecture :
      - ``nn.Embedding(vocab_words_size, embed_dim, padding_idx=padding_idx)``
      - ``nn.LSTM(embed_dim, hidden_dim, bidirectional=bidirectional, batch_first=True)``
      - ``nn.Dropout(dropout)``
      - ``nn.Linear(hidden_dim * num_directions, vocab_lemmas_size)``
      - Masquage des logits hors ``candidate_mask`` avec repli neutre anti-NaN.
    """

    def __init__(
        self,
        vocab_words_size: int,
        vocab_lemmas_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        padding_idx: int = 0,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        if vocab_words_size <= 0 or vocab_lemmas_size <= 0:
            raise ValueError("vocab_words_size et vocab_lemmas_size doivent être > 0.")
        if embed_dim <= 0 or hidden_dim <= 0:
            raise ValueError("embed_dim et hidden_dim doivent être > 0.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout doit être dans [0.0, 1.0).")

        self.vocab_words_size = vocab_words_size
        self.vocab_lemmas_size = vocab_lemmas_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout
        self.padding_idx = padding_idx
        self.bidirectional = bidirectional

        self.embedding = nn.Embedding(
            num_embeddings=vocab_words_size,
            embedding_dim=embed_dim,
            padding_idx=padding_idx,
        )
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            bidirectional=bidirectional,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        lstm_out_dim = hidden_dim * (2 if bidirectional else 1)
        self.classifier = nn.Linear(lstm_out_dim, vocab_lemmas_size)

    @staticmethod
    def ensure_safe_mask(candidate_mask: torch.Tensor) -> torch.Tensor:
        """Garantit qu'aucune ligne (b, t) du masque n'est entièrement False (anti-NaN)."""
        mask = candidate_mask.to(dtype=torch.bool)
        no_candidate = ~mask.any(dim=-1, keepdim=True)
        return mask | no_candidate

    def forward(
        self,
        input_ids: torch.Tensor,
        candidate_mask: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Calcule les logits ``(B, T, |V_l|)`` filtrés avant Softmax.

        Args:
            input_ids: Tenseur ``LongTensor`` de forme ``(B, T)``.
            candidate_mask: Tenseur booléen optionnel de forme ``(B, T, |V_l|)``.
                Les positions ``False`` reçoivent une valeur très négative finie
                (``-1e9`` en float32/64, ``-1e4`` en float16) avant Softmax.
            lengths: Tenseur optionnel de longueurs réelles ``(B,)``.
        """
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids doit être de forme (B, T), reçu {tuple(input_ids.shape)}.")

        seq_len = input_ids.size(1)
        embedded = self.embedding(input_ids)

        if lengths is not None:
            lengths_cpu = lengths.detach().to(device="cpu", dtype=torch.long).clamp(min=1, max=seq_len)
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded,
                lengths_cpu,
                batch_first=True,
                enforce_sorted=False,
            )
            packed_out, _ = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out,
                batch_first=True,
                total_length=seq_len,
            )
        else:
            lstm_out, _ = self.lstm(embedded)

        logits = self.classifier(self.dropout(lstm_out))

        if candidate_mask is not None:
            if candidate_mask.shape != logits.shape:
                raise ValueError(
                    f"candidate_mask doit avoir la forme {tuple(logits.shape)}, "
                    f"reçu {tuple(candidate_mask.shape)}."
                )
            safe_mask = self.ensure_safe_mask(candidate_mask).to(device=logits.device)
            # Valeur finie négative : exp(-1e9) == 0.0 en float32 tout en évitant inf/NaN
            # dans CrossEntropyLoss si une cible dev/test (ex. <UNK>) est hors masque.
            mask_value = -1e4 if logits.dtype == torch.float16 else -1e9
            logits = logits.masked_fill(~safe_mask, mask_value)

        return logits
