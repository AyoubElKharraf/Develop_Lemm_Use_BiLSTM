"""Évaluation du BiLSTM filtré sur Dataset A (test.jsonl) et Dataset B (external_test*.jsonl).

Liaison projet :
  - Charge `checkpoints/bilstm_filtered.pt` (produit par `train.py`) et `LemmaDataset`.
  - Exporte les métriques comparatives (strict, normalisé, ambigu, fallback, débit)
    dans `reports/eval_summary.json` (consommé par `--show-only` et `app.py`).
  - Fournit `inspect_split_errors` pour l'inspection rapide en CLI et dans Streamlit.
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.core.arabic_utils import remove_tashkeel
from src.core.config import ProjectConfig, load_config, resolve_device
from src.data_pipeline.dataset import LemmaDataset, pad_collate_fn, resolve_lmor_candidates
from src.models import BiLSTMFiltered
from src.morphology.morph_analyzer import build_runtime_resolver


def _load_vocab_sizes(cfg: ProjectConfig) -> tuple[int, int]:
    vocab_words_path = cfg.paths.artifacts_dir / "vocab_words.json"
    vocab_lemmas_path = cfg.paths.artifacts_dir / "vocab_lemmas.json"
    for path in (vocab_words_path, vocab_lemmas_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Artefact manquant : {path}. Exécutez d'abord `python -m src.morphology.vocab_lexicon`."
            )

    vocab_words = json.loads(vocab_words_path.read_text(encoding="utf-8"))
    vocab_lemmas = json.loads(vocab_lemmas_path.read_text(encoding="utf-8"))
    return len(vocab_words["id2token"]), len(vocab_lemmas["id2token"])


def _build_token_property_masks(
    dataset: LemmaDataset,
    start_idx: int,
    batch_size: int,
    max_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construit les masques (B, T) des tokens ambigus (>1 candidat) et OOV (0 candidat)."""
    ambiguous_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    fallback_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)

    for i in range(batch_size):
        tokens_norm = dataset.records[start_idx + i]["tokens_norm"][: dataset.max_seq_len]
        for pos, tok_norm in enumerate(tokens_norm):
            valid_ids, is_fallback = resolve_lmor_candidates(
                tok_norm,
                dataset.lmor,
                dataset.vocab_lemmas_size,
                external_resolver=dataset.external_resolver,
            )
            if is_fallback:
                fallback_mask[i, pos] = True
            elif len(valid_ids) > 1:
                ambiguous_mask[i, pos] = True

    return ambiguous_mask, fallback_mask


def evaluate_split(
    model: BiLSTMFiltered,
    split_filename: str,
    cfg: ProjectConfig,
    device: torch.device,
    *,
    external_resolver: Any | None = None,
) -> dict[str, float | int | str]:
    """Évalue un split JSONL et retourne ses métriques d'exactitude, ambiguïté, repli et débit."""
    dataset = LemmaDataset.from_config(
        split_filename, cfg, pad_to_max_len=False, external_resolver=external_resolver
    )
    collate = partial(pad_collate_fn, pad_id=cfg.data.pad_token_id)
    loader = DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    vocab_lemmas = json.loads(
        (cfg.paths.artifacts_dir / "vocab_lemmas.json").read_text(encoding="utf-8")
    )
    id2lemma: dict[str, str] = vocab_lemmas["id2token"]

    model.eval()
    total_tokens = 0
    correct_tokens = 0
    normalized_correct_tokens = 0
    ambiguous_tokens = 0
    ambiguous_correct = 0
    fallback_tokens = 0
    inference_elapsed = 0.0

    offset = 0
    with torch.no_grad():
        for batch in loader:
            word_ids = batch["word_ids"].to(device)
            lemma_ids = batch["lemma_ids"].to(device)
            candidate_mask = batch["candidate_mask"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            seq_lens = batch["seq_lens"]

            bsz, seq_len = word_ids.shape
            ambiguous_mask, fallback_mask = _build_token_property_masks(
                dataset, offset, bsz, seq_len, device
            )
            offset += bsz

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_start = time.perf_counter()
            logits = model(word_ids, candidate_mask, lengths=seq_lens)
            preds = logits.argmax(dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_elapsed += time.perf_counter() - t_start

            is_correct = (preds == lemma_ids) & attention_mask
            total_tokens += int(attention_mask.sum().item())
            correct_tokens += int(is_correct.sum().item())

            for i in range(bsz):
                gold_lemmas = dataset.records[offset - bsz + i]["lemmas"][: dataset.max_seq_len]
                pred_row = preds[i].tolist()
                for pos, gold_lem in enumerate(gold_lemmas):
                    pred_lem = id2lemma.get(str(pred_row[pos]), "")
                    if remove_tashkeel(pred_lem) == remove_tashkeel(gold_lem):
                        normalized_correct_tokens += 1

            amb_valid = ambiguous_mask & attention_mask
            ambiguous_tokens += int(amb_valid.sum().item())
            ambiguous_correct += int((is_correct & amb_valid).sum().item())

            fb_valid = fallback_mask & attention_mask
            fallback_tokens += int(fb_valid.sum().item())

    accuracy = (100.0 * correct_tokens / total_tokens) if total_tokens else 0.0
    normalized_accuracy = (
        (100.0 * normalized_correct_tokens / total_tokens) if total_tokens else 0.0
    )
    error_rate = (100.0 - accuracy) if total_tokens else 0.0
    ambiguous_accuracy = (
        (100.0 * ambiguous_correct / ambiguous_tokens) if ambiguous_tokens else 0.0
    )
    fallback_rate = (100.0 * fallback_tokens / total_tokens) if total_tokens else 0.0
    tokens_per_sec = (total_tokens / inference_elapsed) if inference_elapsed > 0 else 0.0

    return {
        "split": split_filename,
        "sentences": len(dataset),
        "total_tokens": total_tokens,
        "correct_tokens": correct_tokens,
        "accuracy": round(accuracy, 2),
        "normalized_accuracy": round(normalized_accuracy, 2),
        "error_rate": round(error_rate, 2),
        "ambiguous_tokens": ambiguous_tokens,
        "ambiguous_correct": ambiguous_correct,
        "ambiguous_accuracy": round(ambiguous_accuracy, 2),
        "fallback_tokens": fallback_tokens,
        "fallback_rate": round(fallback_rate, 2),
        "elapsed_sec": round(inference_elapsed, 4),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "words_per_sec": round(tokens_per_sec, 2),
    }


def evaluate_all(
    cfg: ProjectConfig | None = None,
    *,
    checkpoint_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Charge le checkpoint bilstm_filtered.pt, évalue Test A et Dataset B, et écrit eval_summary.json."""
    config = cfg or load_config()
    device = torch.device(resolve_device(config.training.device))

    ckpt_path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else config.paths.checkpoints_dir / "bilstm_filtered.pt"
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint introuvable : {ckpt_path}. Entraînez d'abord le modèle (`python -m src.engine.train`)."
        )

    vocab_words_size, vocab_lemmas_size = _load_vocab_sizes(config)
    vocab_lemmas_data = json.loads(
        (config.paths.artifacts_dir / "vocab_lemmas.json").read_text(encoding="utf-8")
    )
    lemma2id: dict[str, int] = vocab_lemmas_data["token2id"]
    external_resolver = build_runtime_resolver(config, lemma2id)

    state = torch.load(ckpt_path, map_location=device)
    model_state = state.get("model_state_dict", state) if isinstance(state, dict) else state
    ckpt_model_cfg = state.get("model_config", {}) if isinstance(state, dict) else {}

    model = BiLSTMFiltered(
        vocab_words_size=vocab_words_size,
        vocab_lemmas_size=vocab_lemmas_size,
        embed_dim=int(ckpt_model_cfg.get("embed_dim", config.model.embed_dim)),
        hidden_dim=int(ckpt_model_cfg.get("hidden_dim", config.model.hidden_dim)),
        dropout=float(ckpt_model_cfg.get("dropout", config.model.dropout)),
        padding_idx=config.data.pad_token_id,
        bidirectional=bool(ckpt_model_cfg.get("bidirectional", config.model.bidirectional)),
    ).to(device)
    model.load_state_dict(model_state)
    model.eval()

    dataset_a_metrics = evaluate_split(
        model, "test.jsonl", config, device, external_resolver=external_resolver
    )
    dataset_b_metrics = evaluate_split(
        model, "external_test.jsonl", config, device, external_resolver=external_resolver
    )

    evaluated_splits: list[tuple[str, dict[str, float | int | str]]] = [
        ("Dataset A (test.jsonl)", dataset_a_metrics),
        ("Dataset B (external_test.jsonl)", dataset_b_metrics),
    ]

    summary: dict[str, Any] = {
        "model": "BiLSTMFiltered",
        "checkpoint": str(ckpt_path),
        "device": str(device),
        "vocab_words_size": vocab_words_size,
        "vocab_lemmas_size": vocab_lemmas_size,
        "morphology": {
            "use_external_analyzer": config.morphology.use_external_analyzer,
            "analyzer_mode": config.morphology.analyzer_mode,
        },
        "dataset_a_test": dataset_a_metrics,
        "dataset_b_external_test": dataset_b_metrics,
    }

    alkhalil_path = config.paths.processed_dir / "external_test_alkhalil.jsonl"
    if alkhalil_path.is_file():
        alkhalil_metrics = evaluate_split(
            model,
            "external_test_alkhalil.jsonl",
            config,
            device,
            external_resolver=external_resolver,
        )
        summary["dataset_b_alkhalil_test"] = alkhalil_metrics
        evaluated_splits.append(("Dataset B2 (external_test_alkhalil.jsonl)", alkhalil_metrics))

    report_path = (
        Path(output_path)
        if output_path is not None
        else config.paths.reports_dir / "eval_summary.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for label, metrics in evaluated_splits:
        print(
            f"[evaluate] {label} | acc={metrics['accuracy']:.2f}% "
            f"(norm={metrics['normalized_accuracy']:.2f}%) | "
            f"err={metrics['error_rate']:.2f}% | amb_acc={metrics['ambiguous_accuracy']:.2f}% | "
            f"fallback={metrics['fallback_rate']:.2f}% | speed={metrics['tokens_per_sec']:.1f} mots/s"
        )
    print(f"[evaluate] Résumé sauvegardé -> {report_path}")
    print()
    print(format_comparison_report(summary))
    return summary


def _ascii_bar(pct: float, width: int = 28) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    return "#" * filled + "-" * (width - filled)


def format_comparison_report(summary: dict[str, Any]) -> str:
    """Formate un tableau comparatif et des barres ASCII pour les 3 jeux de test."""
    corpus_defs = [
        ("UD_Arabic-PADT (test)", "dataset_a_test"),
        ("NEMLAR (external)", "dataset_b_external_test"),
        ("AlKhalil (external)", "dataset_b_alkhalil_test"),
    ]
    rows: list[tuple[str, dict[str, Any]]] = [
        (label, summary[key]) for label, key in corpus_defs if key in summary
    ]
    if not rows:
        return "Aucune métrique disponible dans eval_summary.json."

    lines = [
        "=== Comparaison des 3 Jeux de Test (BiLSTM Filtré) ===",
        f"{'Corpus':<24} | {'Tokens':>8} | {'Exact.':>7} | {'Norm.':>7} | {'Ambigus':>8} | {'Fallback':>8} | {'Mots/s':>8}",
        "-" * 88,
    ]
    for label, m in rows:
        lines.append(
            f"{label:<24} | {int(m.get('total_tokens', 0)):>8} | "
            f"{float(m.get('accuracy', 0.0)):>6.2f}% | "
            f"{float(m.get('normalized_accuracy', 0.0)):>6.2f}% | "
            f"{float(m.get('ambiguous_accuracy', 0.0)):>7.2f}% | "
            f"{float(m.get('fallback_rate', 0.0)):>7.2f}% | "
            f"{float(m.get('tokens_per_sec', 0.0)):>8.1f}"
        )

    chart_metrics = [
        ("Exactitude stricte (%)", "accuracy"),
        ("Exactitude normalisée (%)", "normalized_accuracy"),
        ("Taux de fallback OOV (%)", "fallback_rate"),
    ]
    for title, key in chart_metrics:
        lines.append("")
        lines.append(f"[{title}]")
        for label, m in rows:
            val = float(m.get(key, 0.0))
            lines.append(f"  {label:<24} |{_ascii_bar(val)}| {val:>6.2f}%")

    return "\n".join(lines)


def inspect_split_errors(
    split_filename: str,
    cfg: ProjectConfig | None = None,
    *,
    limit_errors: int = 15,
    max_sentences: int = 200,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inspecte rapidement un échantillon d'erreurs sur un split sans recalculer tout le corpus."""
    config = cfg or load_config(create_dirs=False, apply_seed=False)
    device = torch.device(resolve_device(config.training.device))

    ckpt_path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else config.paths.checkpoints_dir / "bilstm_filtered.pt"
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint introuvable : {ckpt_path}. Entraînez d'abord le modèle (`python -m src.engine.train`)."
        )

    vocab_words_size, vocab_lemmas_size = _load_vocab_sizes(config)
    vocab_lemmas_data = json.loads(
        (config.paths.artifacts_dir / "vocab_lemmas.json").read_text(encoding="utf-8")
    )
    id2lemma: dict[str, str] = vocab_lemmas_data["id2token"]
    lemma2id: dict[str, int] = vocab_lemmas_data["token2id"]
    external_resolver = build_runtime_resolver(config, lemma2id)

    state = torch.load(ckpt_path, map_location=device)
    model_state = state.get("model_state_dict", state) if isinstance(state, dict) else state
    ckpt_model_cfg = state.get("model_config", {}) if isinstance(state, dict) else {}

    model = BiLSTMFiltered(
        vocab_words_size=vocab_words_size,
        vocab_lemmas_size=vocab_lemmas_size,
        embed_dim=int(ckpt_model_cfg.get("embed_dim", config.model.embed_dim)),
        hidden_dim=int(ckpt_model_cfg.get("hidden_dim", config.model.hidden_dim)),
        dropout=float(ckpt_model_cfg.get("dropout", config.model.dropout)),
        padding_idx=config.data.pad_token_id,
        bidirectional=bool(ckpt_model_cfg.get("bidirectional", config.model.bidirectional)),
    ).to(device)
    model.load_state_dict(model_state)
    model.eval()

    dataset = LemmaDataset.from_config(
        split_filename, config, pad_to_max_len=False, external_resolver=external_resolver
    )

    errors: list[dict[str, Any]] = []
    inspected_sentences = 0
    inspected_tokens = 0
    tashkeel_only_errors = 0
    oov_fallback_errors = 0
    lmor_choice_errors = 0

    limit = max(1, limit_errors)
    sent_cap = min(len(dataset), max(1, max_sentences))

    with torch.no_grad():
        for idx in range(sent_cap):
            rec = dataset.records[idx]
            item = dataset[idx]
            word_ids = item["word_ids"].unsqueeze(0).to(device)
            cand_mask = item["candidate_mask"].unsqueeze(0).to(device)
            lengths = torch.tensor([item["seq_len"]], dtype=torch.long)

            logits = model(word_ids, cand_mask, lengths=lengths)
            probs = torch.softmax(logits, dim=-1)
            best_probs, best_ids = probs.max(dim=-1)

            inspected_sentences += 1
            tokens_norm = rec["tokens_norm"][: dataset.max_seq_len]
            gold_lemmas = rec["lemmas"][: dataset.max_seq_len]

            for tok_norm, gold_lem, pred_id, prob in zip(
                tokens_norm, gold_lemmas, best_ids[0].tolist(), best_probs[0].tolist()
            ):
                inspected_tokens += 1
                pred_lem = id2lemma.get(str(pred_id), config.data.unk_lemma)
                if pred_lem == gold_lem:
                    continue

                valid_ids, is_fallback = resolve_lmor_candidates(
                    tok_norm,
                    dataset.lmor,
                    dataset.vocab_lemmas_size,
                    external_resolver=external_resolver,
                )
                if remove_tashkeel(pred_lem) == remove_tashkeel(gold_lem):
                    error_type = "Écart vocalisation (tashkeel)"
                    tashkeel_only_errors += 1
                elif is_fallback:
                    error_type = "OOV (repli)"
                    oov_fallback_errors += 1
                else:
                    error_type = "Erreur L_mor / contexte"
                    lmor_choice_errors += 1

                if len(errors) < limit:
                    errors.append(
                        {
                            "token_norm": tok_norm,
                            "expected_lemma": gold_lem,
                            "predicted_lemma": pred_lem,
                            "prob": round(float(prob), 4),
                            "in_lmor": not is_fallback,
                            "is_fallback": is_fallback,
                            "n_candidates": 0 if is_fallback else len(valid_ids),
                            "error_type": error_type,
                        }
                    )

            if len(errors) >= limit:
                break

    return {
        "split": split_filename,
        "inspected_sentences": inspected_sentences,
        "inspected_tokens": inspected_tokens,
        "errors": errors,
        "tashkeel_only_errors": tashkeel_only_errors,
        "oov_fallback_errors": oov_fallback_errors,
        "lmor_choice_errors": lmor_choice_errors,
    }


def format_error_inspection(report: dict[str, Any]) -> str:
    """Formate le tableau d'inspection d'erreurs pour la CLI."""
    errors = report.get("errors", [])
    lines = [
        f"=== Inspection d'erreurs : {report['split']} "
        f"({report['inspected_sentences']} phrases, {report['inspected_tokens']} tokens) ===",
        f"Répartition : Vocalisation={report['tashkeel_only_errors']} | "
        f"OOV (repli)={report['oov_fallback_errors']} | L_mor/contexte={report['lmor_choice_errors']}",
        "",
    ]
    if not errors:
        lines.append("Aucune erreur détectée sur l'échantillon.")
        return "\n".join(lines)

    lines.append(
        f"{'Mot norm.':<16} | {'Attendu':<14} | {'Prédit':<14} | {'Proba':>7} | {'Statut':<12} | {'Type erreur'}"
    )
    lines.append("-" * 96)
    for err in errors:
        statut = "OOV (repli)" if err["is_fallback"] else f"L_mor ({err['n_candidates']})"
        lines.append(
            f"{str(err['token_norm']):<16} | {str(err['expected_lemma']):<14} | "
            f"{str(err['predicted_lemma']):<14} | {float(err['prob']):>7.4f} | "
            f"{statut:<12} | {err['error_type']}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation multi-corpus du BiLSTM Filtré")
    parser.add_argument("--config", type=str, default=None, help="Chemin vers config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Chemin vers bilstm_filtered.pt")
    parser.add_argument("--output", type=str, default=None, help="Chemin vers eval_summary.json")
    parser.add_argument(
        "--show-only",
        action="store_true",
        help="Affiche directement le comparatif et les barres ASCII depuis reports/eval_summary.json",
    )
    parser.add_argument(
        "--inspect-errors",
        nargs="?",
        const="test.jsonl",
        default=None,
        help="Inspecte un échantillon d'erreurs sur un split (ex. test.jsonl, external_test.jsonl, external_test_alkhalil.jsonl)",
    )
    parser.add_argument(
        "--limit-errors",
        type=int,
        default=15,
        help="Nombre maximal d'erreurs affichées avec --inspect-errors (défaut: 15)",
    )
    parser.add_argument(
        "--max-sentences",
        type=int,
        default=200,
        help="Nombre maximal de phrases scannées avec --inspect-errors (défaut: 200)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.inspect_errors is not None:
        report = inspect_split_errors(
            args.inspect_errors,
            cfg,
            limit_errors=args.limit_errors,
            max_sentences=args.max_sentences,
            checkpoint_path=args.checkpoint,
        )
        print(format_error_inspection(report))
        return

    if args.show_only:
        report_path = Path(args.output) if args.output else cfg.paths.reports_dir / "eval_summary.json"
        if not report_path.is_file():
            raise FileNotFoundError(f"Rapport introuvable : {report_path}")
        summary = json.loads(report_path.read_text(encoding="utf-8"))
        print(format_comparison_report(summary))
        return

    evaluate_all(cfg, checkpoint_path=args.checkpoint, output_path=args.output)


if __name__ == "__main__":
    main()
