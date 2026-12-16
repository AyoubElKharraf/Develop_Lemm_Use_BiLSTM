"""Dataset PyTorch, masque morphologique 3D (B, T, |V_l|) et repli anti-NaN.

Liaison projet :
  - Fait le pont entre les JSONL (`data/processed/`), les artefacts (`artifacts/`)
    et le modèle `BiLSTMFiltered` (`src/models/bilstm_filtered.py`).
  - Partage `resolve_lmor_candidates`, `resolve_word_id` et `build_candidate_mask`
    avec `train.py`, `evaluate.py`, `predict.py` et `app.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from src.core.arabic_utils import generate_clitic_candidates
from src.core.config import ProjectConfig


def _load_json_dict(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier JSON introuvable : {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_lmor_candidates(
    tok_norm: str,
    lmor: dict[str, list[int]],
    vocab_lemmas_size: int,
    *,
    external_resolver: Any | None = None,
) -> tuple[list[int], bool]:
    """Résout les IDs candidats dans L_mor (direct, sans clitiques, puis analyseur externe).

    Retourne ``(valid_ids, is_fallback)`` où ``is_fallback`` vaut ``True`` uniquement
    si aucune variante morphologique n'est trouvée.
    """
    for cand in generate_clitic_candidates(tok_norm):
        raw_ids = lmor.get(cand, [])
        valid_ids = [cid for cid in raw_ids if 0 <= cid < vocab_lemmas_size]
        if valid_ids:
            return valid_ids, False

    if external_resolver is not None:
        ext_ids = [
            cid
            for cid in external_resolver.resolve(tok_norm)
            if 0 <= cid < vocab_lemmas_size
        ]
        if ext_ids:
            return ext_ids, False

    return [], True


def resolve_word_id(
    tok_norm: str,
    word2id: dict[str, int],
    unk_id: int,
) -> int:
    """Résout l'ID d'un mot dans V_m (direct puis sans proclitiques avant <UNK>)."""
    for cand in generate_clitic_candidates(tok_norm):
        if cand in word2id:
            return word2id[cand]
    return unk_id


def build_candidate_mask(
    tokens_norm: list[str],
    lmor: dict[str, list[int]],
    vocab_lemmas_size: int,
    *,
    device: str | torch.device = "cpu",
    external_resolver: Any | None = None,
) -> tuple[torch.Tensor, int]:
    """Construit le masque booléen (1, T, |V_l|) avec repli neutre anti-NaN si OOV."""
    seq_len = len(tokens_norm)
    mask = torch.zeros((1, seq_len, vocab_lemmas_size), dtype=torch.bool, device=device)
    fallback_count = 0

    for idx, tok_norm in enumerate(tokens_norm):
        valid_ids, is_fallback = resolve_lmor_candidates(
            tok_norm, lmor, vocab_lemmas_size, external_resolver=external_resolver
        )
        if not is_fallback:
            mask[0, idx, valid_ids] = True
        else:
            mask[0, idx, :] = True
            fallback_count += 1

    return mask, fallback_count


class LemmaDataset(Dataset[dict[str, Any]]):
    """Dataset PyTorch encodant (tokens_norm, lemmas) et le masque morphologique L_mor.

    Chaque élément retourné par ``__getitem__`` contient :
      - ``word_ids`` : ``LongTensor`` de forme ``(T,)``
      - ``lemma_ids`` : ``LongTensor`` de forme ``(T,)``
      - ``candidate_mask`` : ``BoolTensor`` de forme ``(T, |V_l|)`` (repli ``True`` si ``<PAD>`` ou OOV)
      - ``attention_mask`` : ``BoolTensor`` de forme ``(T,)``
      - ``seq_len`` : ``int`` (longueur réelle tronquée à ``max_seq_len``)
      - ``fallback_count`` : ``int`` (nombre de mots non-PAD absents de ``lmor``)
      - ``ambiguous_count`` : ``int`` (nombre de mots non-PAD avec >1 candidat dans ``lmor``)
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        vocab_words: str | Path | dict[str, Any],
        vocab_lemmas: str | Path | dict[str, Any],
        lmor: str | Path | dict[str, list[int]],
        *,
        max_seq_len: int = 57,
        pad_id: int = 0,
        unk_id: int = 1,
        pad_to_max_len: bool = True,
        external_resolver: Any | None = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        if not self.jsonl_path.is_file():
            raise FileNotFoundError(f"Fichier JSONL introuvable : {self.jsonl_path}")

        vw_data = _load_json_dict(vocab_words)
        vl_data = _load_json_dict(vocab_lemmas)
        self.word2id: dict[str, int] = vw_data["token2id"]
        self.lemma2id: dict[str, int] = vl_data["token2id"]
        self.vocab_lemmas_size: int = len(vl_data["id2token"])
        self.lmor: dict[str, list[int]] = _load_json_dict(lmor)

        self.max_seq_len = max_seq_len
        self.pad_id = pad_id
        self.unk_id = unk_id
        self.pad_to_max_len = pad_to_max_len
        self.external_resolver = external_resolver

        self.records: list[dict[str, list[str]]] = []
        with self.jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("tokens_norm") and rec.get("lemmas"):
                    self.records.append(rec)

    @classmethod
    def from_config(
        cls,
        split_filename: str,
        cfg: ProjectConfig,
        *,
        pad_to_max_len: bool = True,
        external_resolver: Any | None = None,
    ) -> LemmaDataset:
        """Construit un LemmaDataset directement à partir de ProjectConfig."""
        return cls(
            jsonl_path=cfg.paths.processed_dir / split_filename,
            vocab_words=cfg.paths.artifacts_dir / "vocab_words.json",
            vocab_lemmas=cfg.paths.artifacts_dir / "vocab_lemmas.json",
            lmor=cfg.paths.artifacts_dir / "lmor.json",
            max_seq_len=cfg.data.max_seq_len,
            pad_id=cfg.data.pad_token_id,
            unk_id=cfg.data.unk_token_id,
            pad_to_max_len=pad_to_max_len,
            external_resolver=external_resolver,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        tokens_norm = rec["tokens_norm"][: self.max_seq_len]
        lemmas = rec["lemmas"][: self.max_seq_len]
        seq_len = len(tokens_norm)

        target_len = self.max_seq_len if self.pad_to_max_len else seq_len
        pad_len = target_len - seq_len

        word_ids_list = [
            resolve_word_id(tok, self.word2id, self.unk_id) for tok in tokens_norm
        ] + [self.pad_id] * pad_len
        lemma_ids_list = [self.lemma2id.get(lem, self.unk_id) for lem in lemmas] + [
            self.pad_id
        ] * pad_len
        attn_list = [True] * seq_len + [False] * pad_len

        # Masque (T, |V_l|) : par défaut True sur le padding (repli neutre anti-NaN)
        candidate_mask = torch.ones((target_len, self.vocab_lemmas_size), dtype=torch.bool)
        fallback_count = 0
        ambiguous_count = 0

        for pos, tok_norm in enumerate(tokens_norm):
            valid_ids, is_fallback = resolve_lmor_candidates(
                tok_norm,
                self.lmor,
                self.vocab_lemmas_size,
                external_resolver=self.external_resolver,
            )
            if not is_fallback:
                candidate_mask[pos, :] = False
                candidate_mask[pos, valid_ids] = True
                if len(valid_ids) > 1:
                    ambiguous_count += 1
            else:
                # Repli anti-NaN : toute la ligne reste à True
                fallback_count += 1

        return {
            "word_ids": torch.tensor(word_ids_list, dtype=torch.long),
            "lemma_ids": torch.tensor(lemma_ids_list, dtype=torch.long),
            "candidate_mask": candidate_mask,
            "attention_mask": torch.tensor(attn_list, dtype=torch.bool),
            "seq_len": seq_len,
            "fallback_count": fallback_count,
            "ambiguous_count": ambiguous_count,
        }

    def compute_fallback_stats(self) -> dict[str, float | int]:
        """Calcule le taux de fallback OOV sur tout le split sans allouer les masques 3D."""
        total_tokens = 0
        fallback_tokens = 0
        ambiguous_tokens = 0

        for rec in self.records:
            for tok_norm in rec["tokens_norm"][: self.max_seq_len]:
                total_tokens += 1
                valid_ids, is_fallback = resolve_lmor_candidates(
                    tok_norm,
                    self.lmor,
                    self.vocab_lemmas_size,
                    external_resolver=self.external_resolver,
                )
                if is_fallback:
                    fallback_tokens += 1
                elif len(valid_ids) > 1:
                    ambiguous_tokens += 1

        fallback_rate = (100.0 * fallback_tokens / total_tokens) if total_tokens else 0.0
        ambiguous_rate = (100.0 * ambiguous_tokens / total_tokens) if total_tokens else 0.0
        return {
            "sentences": len(self.records),
            "total_tokens": total_tokens,
            "fallback_tokens": fallback_tokens,
            "fallback_rate_pct": round(fallback_rate, 2),
            "ambiguous_tokens": ambiguous_tokens,
            "ambiguous_rate_pct": round(ambiguous_rate, 2),
        }


ArabicLemmaDataset = LemmaDataset


def pad_collate_fn(batch: list[dict[str, Any]], pad_id: int = 0) -> dict[str, Any]:
    """Assemble un batch en tenseurs paddés (B, T) et masque 3D (B, T, |V_l|)."""
    if not batch:
        raise ValueError("Le batch ne peut pas être vide.")

    max_len = max(item["word_ids"].size(0) for item in batch)
    vocab_lemmas_size = batch[0]["candidate_mask"].size(1)
    batch_size = len(batch)

    word_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    lemma_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    candidate_mask = torch.ones((batch_size, max_len, vocab_lemmas_size), dtype=torch.bool)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    seq_lens = torch.zeros((batch_size,), dtype=torch.long)

    fallback_tokens = 0
    ambiguous_tokens = 0

    for i, item in enumerate(batch):
        length = item["word_ids"].size(0)
        word_ids[i, :length] = item["word_ids"]
        lemma_ids[i, :length] = item["lemma_ids"]
        candidate_mask[i, :length, :] = item["candidate_mask"]
        attention_mask[i, :length] = item["attention_mask"]
        seq_lens[i] = item["seq_len"]
        fallback_tokens += int(item["fallback_count"])
        ambiguous_tokens += int(item["ambiguous_count"])

    return {
        "word_ids": word_ids,
        "lemma_ids": lemma_ids,
        "candidate_mask": candidate_mask,
        "attention_mask": attention_mask,
        "seq_lens": seq_lens,
        "fallback_tokens": fallback_tokens,
        "ambiguous_tokens": ambiguous_tokens,
    }
