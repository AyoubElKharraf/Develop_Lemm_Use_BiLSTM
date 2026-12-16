"""Construction de vocab_words.json, vocab_lemmas.json et lmor.json sans fuite.

Liaison projet :
  - Consomme uniquement `data/processed/train.jsonl` (zéro fuite depuis dev/test/Dataset B)
    et l'analyseur défini dans `src/morphology/morph_analyzer.py`.
  - Produit les 3 artefacts figés dans `artifacts/` utilisés par `dataset.py`,
    `train.py`, `evaluate.py`, `predict.py` et `app.py`.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.core.arabic_utils import normalize_arabic
from src.core.config import ProjectConfig, load_config
from src.morphology.morph_analyzer import BaseMorphAnalyzer, create_morph_analyzer


def _save_json(payload: object, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _build_vocab_dict(
    tokens: list[str],
    *,
    pad_token: str,
    unk_token: str,
    pad_id: int,
    unk_id: int,
) -> dict[str, dict[str, object]]:
    token2id: dict[str, int] = {pad_token: pad_id, unk_token: unk_id}
    next_id = max(pad_id, unk_id) + 1

    for tok in sorted(set(tokens)):
        if tok not in token2id:
            token2id[tok] = next_id
            next_id += 1

    id2token: dict[str, str] = {str(idx): tok for tok, idx in token2id.items()}
    return {"token2id": token2id, "id2token": id2token}


def build_vocabularies_and_lmor(
    cfg: ProjectConfig | None = None,
    *,
    analyzer: BaseMorphAnalyzer | None = None,
    analyzer_mode: str = "train_cache",
    cache_path: str | Path | None = None,
) -> dict[str, Path]:
    """Génère V_m, V_l et L_mor exclusivement depuis data/processed/train.jsonl."""
    config = cfg or load_config()
    train_path = config.paths.processed_dir / "train.jsonl"
    if not train_path.is_file():
        raise FileNotFoundError(
            f"train.jsonl introuvable : {train_path}. Exécutez d'abord preprocess.py."
        )

    # observed_words / observed_lemmas servent à bâtir V_m et V_l ;
    # train_pairs mémorise les couples (mot_norm, lemme) observés dans train.jsonl.
    observed_words: list[str] = []
    observed_lemmas: list[str] = []
    train_pairs: dict[str, set[str]] = defaultdict(set)

    with train_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            for tok, lem in zip(record.get("tokens_norm", []), record.get("lemmas", [])):
                word_norm = normalize_arabic(str(tok))
                lemma_clean = str(lem).strip()
                if not word_norm or not lemma_clean:
                    continue
                observed_words.append(word_norm)
                observed_lemmas.append(lemma_clean)
                train_pairs[word_norm].add(lemma_clean)

    vocab_words = _build_vocab_dict(
        observed_words,
        pad_token=config.data.pad_token,
        unk_token=config.data.unk_token,
        pad_id=config.data.pad_token_id,
        unk_id=config.data.unk_token_id,
    )
    vocab_lemmas = _build_vocab_dict(
        observed_lemmas,
        pad_token=config.data.pad_lemma,
        unk_token=config.data.unk_lemma,
        pad_id=config.data.pad_lemma_id,
        unk_id=config.data.unk_lemma_id,
    )

    morph_analyzer = analyzer or create_morph_analyzer(
        mode=analyzer_mode,
        train_jsonl_path=train_path,
        cache_path=cache_path,
    )

    lemma2id: dict[str, int] = vocab_lemmas["token2id"]  # type: ignore[assignment]
    lmor: dict[str, list[int]] = {}
    ambiguous_words = 0

    for word_norm in sorted(train_pairs.keys()):
        candidates = set(train_pairs[word_norm])
        candidates.update(morph_analyzer.get_candidate_lemmas(word_norm))
        candidate_ids = sorted({lemma2id[lem] for lem in candidates if lem in lemma2id})
        if candidate_ids:
            lmor[word_norm] = candidate_ids
            if len(candidate_ids) > 1:
                ambiguous_words += 1

    vocab_words_path = config.paths.artifacts_dir / "vocab_words.json"
    vocab_lemmas_path = config.paths.artifacts_dir / "vocab_lemmas.json"
    lmor_path = config.paths.artifacts_dir / "lmor.json"

    _save_json(vocab_words, vocab_words_path)
    _save_json(vocab_lemmas, vocab_lemmas_path)
    _save_json(lmor, lmor_path)

    total_words = len(vocab_words["token2id"])
    total_lemmas = len(vocab_lemmas["token2id"])
    amb_pct = (100.0 * ambiguous_words / len(lmor)) if lmor else 0.0
    print(f"[vocab_lexicon] |V_m| = {total_words} mots -> {vocab_words_path}")
    print(f"[vocab_lexicon] |V_l| = {total_lemmas} lemmes -> {vocab_lemmas_path}")
    print(
        f"[vocab_lexicon] |L_mor| = {len(lmor)} entrées "
        f"({ambiguous_words} ambiguës, {amb_pct:.2f} %) -> {lmor_path}"
    )

    return {
        "vocab_words": vocab_words_path,
        "vocab_lemmas": vocab_lemmas_path,
        "lmor": lmor_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Construction de vocab_words.json, vocab_lemmas.json et lmor.json (train uniquement)"
    )
    parser.add_argument(
        "--analyzer",
        choices=["train_cache", "alkhalil_cache", "camel"],
        default="train_cache",
        help="Mode d'analyseur morphologique (défaut: train_cache)",
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default=None,
        help="Chemin optionnel vers un cache JSON morphologique (ex. AlKhalil)",
    )
    args = parser.parse_args()
    build_vocabularies_and_lmor(analyzer_mode=args.analyzer, cache_path=args.cache_path)


if __name__ == "__main__":
    main()
