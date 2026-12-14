"""Inférence en ligne de commande (CLI) pour le BiLSTM filtré."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.core.arabic_utils import normalize_arabic, tokenize_for_inference
from src.core.config import ProjectConfig, load_config, resolve_device
from src.data_pipeline.dataset import build_candidate_mask, resolve_word_id
from src.morphology.morph_analyzer import build_runtime_resolver


def _load_artifacts(
    cfg: ProjectConfig,
) -> tuple[dict[str, int], dict[str, str], dict[str, list[int]]]:
    vocab_words_path = cfg.paths.artifacts_dir / "vocab_words.json"
    vocab_lemmas_path = cfg.paths.artifacts_dir / "vocab_lemmas.json"
    lmor_path = cfg.paths.artifacts_dir / "lmor.json"

    for path in (vocab_words_path, vocab_lemmas_path, lmor_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Artefact manquant : {path}. Exécutez d'abord `python -m src.morphology.vocab_lexicon`."
            )

    vocab_words = json.loads(vocab_words_path.read_text(encoding="utf-8"))
    vocab_lemmas = json.loads(vocab_lemmas_path.read_text(encoding="utf-8"))
    lmor = json.loads(lmor_path.read_text(encoding="utf-8"))
    return vocab_words["token2id"], vocab_lemmas["id2token"], lmor


def predict_sentence(
    text: str,
    *,
    cfg: ProjectConfig | None = None,
    checkpoint_path: str | Path | None = None,
) -> list[tuple[str, str, float]]:
    """Prédit (mot_original, lemme_vocalisé, probabilité) pour chaque mot d'une phrase."""
    config = cfg or load_config()
    device = resolve_device(config.training.device)

    raw_tokens = tokenize_for_inference(text)
    if not raw_tokens:
        return []

    word2id, id2lemma, lmor = _load_artifacts(config)
    vocab_words_size = len(word2id)
    vocab_lemmas_size = len(id2lemma)
    lemma2id = {lem: int(idx) for idx, lem in id2lemma.items()}
    external_resolver = build_runtime_resolver(config, lemma2id)

    try:
        from src.models.bilstm_filtered import BiLSTMFiltered
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Le modèle BiLSTMFiltered (Lot 2 — src/models/bilstm_filtered.py) "
            "n'est pas encore implémenté."
        ) from exc

    ckpt_path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else config.paths.checkpoints_dir / "bilstm_filtered.pt"
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint introuvable : {ckpt_path}. Entraînez d'abord le modèle (`src.engine.train`)."
        )

    model = BiLSTMFiltered(
        vocab_words_size=vocab_words_size,
        vocab_lemmas_size=vocab_lemmas_size,
        embed_dim=config.model.embed_dim,
        hidden_dim=config.model.hidden_dim,
        dropout=config.model.dropout,
        padding_idx=config.data.pad_token_id,
    ).to(device)

    state = torch.load(ckpt_path, map_location=device)
    model_state = state.get("model_state_dict", state) if isinstance(state, dict) else state
    model.load_state_dict(model_state)
    model.eval()

    tokens_norm = [normalize_arabic(tok) for tok in raw_tokens]
    unk_id = config.data.unk_token_id
    word_ids = torch.tensor(
        [[resolve_word_id(tok, word2id, unk_id) for tok in tokens_norm]],
        dtype=torch.long,
        device=device,
    )
    candidate_mask, _ = build_candidate_mask(
        tokens_norm,
        lmor,
        vocab_lemmas_size,
        device=device,
        external_resolver=external_resolver,
    )

    with torch.no_grad():
        logits = model(word_ids, candidate_mask)
        probs = torch.softmax(logits, dim=-1)
        best_probs, best_ids = probs.max(dim=-1)

    predictions: list[tuple[str, str, float]] = []
    for raw_tok, pred_id, prob in zip(
        raw_tokens, best_ids[0].tolist(), best_probs[0].tolist()
    ):
        lemma_pred = id2lemma.get(str(pred_id), config.data.unk_lemma)
        predictions.append((raw_tok, lemma_pred, float(prob)))

    return predictions


def _format_table(results: list[tuple[str, str, float]]) -> str:
    if not results:
        return "Aucun mot à lemmatiser."
    lines = [
        f"{'Mot':<20} | {'Lemme vocalisé':<20} | {'Probabilité':>11}",
        "-" * 58,
    ]
    for word, lemma, prob in results:
        lines.append(f"{word:<20} | {lemma:<20} | {prob:>10.4f}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lemmatisation arabe CLI (BiLSTM Filtré)")
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Phrase arabe à lemmatiser",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Chemin optionnel vers le checkpoint .pt",
    )
    args = parser.parse_args()

    results = predict_sentence(args.text, checkpoint_path=args.checkpoint)
    print(_format_table(results))


if __name__ == "__main__":
    main()
