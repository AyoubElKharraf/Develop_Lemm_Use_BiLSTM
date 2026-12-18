"""Boucle d'entraînement du BiLSTM filtré sur Dataset A (train/dev).

Liaison projet :
  - Lit `train.jsonl` et `dev.jsonl` via `LemmaDataset` (`src/data_pipeline/dataset.py`).
  - Entraîne `BiLSTMFiltered` (`src/models/bilstm_filtered.py`) selon `config.yaml`.
  - Sauvegarde le meilleur checkpoint sur `dev` dans `checkpoints/bilstm_filtered.pt`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.core.config import ProjectConfig, load_config, resolve_device, set_seed
from src.data_pipeline.dataset import LemmaDataset, pad_collate_fn
from src.models import BiLSTMFiltered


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


def _evaluate_dev(
    model: BiLSTMFiltered,
    dev_loader: DataLoader[dict[str, Any]],
    criterion: nn.Module,
    vocab_lemmas_size: int,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0

    with torch.no_grad():
        for batch in dev_loader:
            word_ids = batch["word_ids"].to(device)
            lemma_ids = batch["lemma_ids"].to(device)
            candidate_mask = batch["candidate_mask"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            seq_lens = batch["seq_lens"]

            logits = model(word_ids, candidate_mask, lengths=seq_lens)
            loss = criterion(logits.view(-1, vocab_lemmas_size), lemma_ids.view(-1))

            batch_tokens = int(attention_mask.sum().item())
            total_loss += float(loss.item()) * batch_tokens
            total_tokens += batch_tokens

            preds = logits.argmax(dim=-1)
            correct_tokens += int(((preds == lemma_ids) & attention_mask).sum().item())

    avg_loss = (total_loss / total_tokens) if total_tokens else 0.0
    accuracy_pct = (100.0 * correct_tokens / total_tokens) if total_tokens else 0.0
    return avg_loss, accuracy_pct


def train(
    cfg: ProjectConfig | None = None,
    *,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Entraîne BiLSTMFiltered sur train.jsonl et sauvegarde le meilleur checkpoint sur dev.jsonl."""
    config = cfg or load_config()
    set_seed(config.training.seed)
    device = torch.device(resolve_device(config.training.device))

    vocab_words_size, vocab_lemmas_size = _load_vocab_sizes(config)

    train_dataset = LemmaDataset.from_config("train.jsonl", config, pad_to_max_len=False)
    dev_dataset = LemmaDataset.from_config("dev.jsonl", config, pad_to_max_len=False)

    collate = partial(pad_collate_fn, pad_id=config.data.pad_token_id)
    generator = torch.Generator()
    generator.manual_seed(config.training.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=generator,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    model = BiLSTMFiltered(
        vocab_words_size=vocab_words_size,
        vocab_lemmas_size=vocab_lemmas_size,
        embed_dim=config.model.embed_dim,
        hidden_dim=config.model.hidden_dim,
        dropout=config.model.dropout,
        padding_idx=config.data.pad_token_id,
        bidirectional=config.model.bidirectional,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=config.data.pad_lemma_id)

    ckpt_path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else config.paths.checkpoints_dir / "bilstm_filtered.pt"
    )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_dev_acc = -1.0
    best_dev_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, float | int]] = []

    print(
        f"[train] Device={device} | |V_m|={vocab_words_size} | |V_l|={vocab_lemmas_size} | "
        f"train={len(train_dataset)} phrases | dev={len(dev_dataset)} phrases"
    )

    for epoch in range(1, config.training.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_tokens = 0
        train_correct = 0

        progress = tqdm(train_loader, desc=f"Époque {epoch}/{config.training.epochs}", leave=False)
        for batch in progress:
            word_ids = batch["word_ids"].to(device)
            lemma_ids = batch["lemma_ids"].to(device)
            candidate_mask = batch["candidate_mask"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            seq_lens = batch["seq_lens"]

            optimizer.zero_grad(set_to_none=True)
            logits = model(word_ids, candidate_mask, lengths=seq_lens)
            loss = criterion(logits.view(-1, vocab_lemmas_size), lemma_ids.view(-1))
            loss.backward()

            if config.training.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.training.grad_clip)
            optimizer.step()

            batch_tokens = int(attention_mask.sum().item())
            train_loss_sum += float(loss.item()) * batch_tokens
            train_tokens += batch_tokens
            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                train_correct += int(((preds == lemma_ids) & attention_mask).sum().item())

        train_loss = (train_loss_sum / train_tokens) if train_tokens else 0.0
        train_acc = (100.0 * train_correct / train_tokens) if train_tokens else 0.0

        dev_loss, dev_acc = _evaluate_dev(
            model,
            dev_loader,
            criterion,
            vocab_lemmas_size,
            device,
        )

        epoch_stats: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_accuracy": round(train_acc, 2),
            "dev_loss": round(dev_loss, 4),
            "dev_accuracy": round(dev_acc, 2),
        }
        history.append(epoch_stats)

        improved = (dev_acc > best_dev_acc) or (
            abs(dev_acc - best_dev_acc) < 1e-9 and dev_loss < best_dev_loss
        )
        marker = ""
        if improved:
            best_dev_acc = dev_acc
            best_dev_loss = dev_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_dev_accuracy": round(best_dev_acc, 4),
                    "best_dev_loss": round(best_dev_loss, 6),
                    "vocab_words_size": vocab_words_size,
                    "vocab_lemmas_size": vocab_lemmas_size,
                    "padding_idx": config.data.pad_token_id,
                    "model_config": asdict(config.model),
                    "history": history,
                },
                ckpt_path,
            )
            marker = " [BEST]"

        print(
            f"[train] Époque {epoch:02d}/{config.training.epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}% | "
            f"dev_loss={dev_loss:.4f} dev_acc={dev_acc:.2f}%{marker}"
        )

    return {
        "checkpoint_path": str(ckpt_path),
        "best_epoch": best_epoch,
        "best_dev_accuracy": round(best_dev_acc, 2),
        "best_dev_loss": round(best_dev_loss, 4),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement du BiLSTM Filtré")
    parser.add_argument("--config", type=str, default=None, help="Chemin vers config.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Nombre d'époques")
    parser.add_argument("--batch-size", type=int, default=None, help="Taille des batchs")
    parser.add_argument("--lr", type=float, default=None, help="Taux d'apprentissage")
    parser.add_argument("--checkpoint", type=str, default=None, help="Chemin du checkpoint de sortie")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.lr is not None:
        cfg.training.lr = args.lr

    summary = train(cfg, checkpoint_path=args.checkpoint)
    print(
        f"[train] Terminé : meilleur checkpoint époque {summary['best_epoch']} "
        f"(dev_acc={summary['best_dev_accuracy']:.2f}%) -> {summary['checkpoint_path']}"
    )


if __name__ == "__main__":
    main()
