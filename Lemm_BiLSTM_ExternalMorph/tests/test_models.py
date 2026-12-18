"""Tests unitaires Lot 2 : BiLSTMFiltered (shapes, masquage Softmax, gradients et anti-NaN)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from src.core.config import DataConfig, ModelConfig, PathsConfig, ProjectConfig, TrainingConfig
from src.engine.evaluate import evaluate_all, inspect_split_errors
from src.engine.predict import predict_sentence, predict_sentence_detailed
from src.engine.train import train
from src.models import BiLSTMFiltered


def test_bilstm_filtered_output_shape_and_lengths() -> None:
    model = BiLSTMFiltered(
        vocab_words_size=20,
        vocab_lemmas_size=12,
        embed_dim=16,
        hidden_dim=8,
        dropout=0.3,
        padding_idx=0,
    )
    input_ids = torch.tensor([[2, 3, 4, 0], [5, 6, 0, 0]], dtype=torch.long)
    lengths = torch.tensor([3, 2], dtype=torch.long)
    candidate_mask = torch.ones((2, 4, 12), dtype=torch.bool)

    logits_no_len = model(input_ids, candidate_mask)
    logits_with_len = model(input_ids, candidate_mask, lengths=lengths)

    assert logits_no_len.shape == (2, 4, 12)
    assert logits_with_len.shape == (2, 4, 12)
    assert torch.isfinite(logits_with_len).all()


def test_bilstm_filtered_masking_zeroes_invalid_probabilities() -> None:
    torch.manual_seed(42)
    model = BiLSTMFiltered(
        vocab_words_size=10,
        vocab_lemmas_size=8,
        embed_dim=16,
        hidden_dim=8,
        dropout=0.0,
        padding_idx=0,
    )
    model.eval()

    input_ids = torch.tensor([[2, 3, 4]], dtype=torch.long)
    candidate_mask = torch.zeros((1, 3, 8), dtype=torch.bool)
    # Position 0 : candidats [2, 5]
    candidate_mask[0, 0, [2, 5]] = True
    # Position 1 : candidat unique [3]
    candidate_mask[0, 1, 3] = True
    # Position 2 : aucun candidat (tout False -> repli neutre anti-NaN)

    with torch.no_grad():
        logits = model(input_ids, candidate_mask)
        probs = torch.softmax(logits, dim=-1)

    assert not torch.isnan(probs).any()
    assert torch.allclose(probs.sum(dim=-1), torch.ones((1, 3)), atol=1e-6)

    # Hors masque -> probabilité strictement nulle
    invalid_pos0 = probs[0, 0, ~candidate_mask[0, 0]]
    assert torch.all(invalid_pos0 == 0.0)
    assert probs[0, 0, [2, 5]].sum().item() > 0.9999

    invalid_pos1 = probs[0, 1, ~candidate_mask[0, 1]]
    assert torch.all(invalid_pos1 == 0.0)
    assert abs(probs[0, 1, 3].item() - 1.0) < 1e-6

    # Position 2 (repli neutre) -> distribution valide sur tout |V_l|
    assert torch.all(probs[0, 2] > 0.0)


def test_bilstm_filtered_backward_no_nan_or_inf_gradients() -> None:
    torch.manual_seed(42)
    model = BiLSTMFiltered(
        vocab_words_size=15,
        vocab_lemmas_size=10,
        embed_dim=16,
        hidden_dim=8,
        dropout=0.3,
        padding_idx=0,
    )
    model.train()

    input_ids = torch.tensor([[2, 3, 4, 0], [5, 6, 0, 0]], dtype=torch.long)
    # Cibles incluant <PAD>=0 et un <UNK>=1 hors masque pour éprouver la stabilité numérique
    target_ids = torch.tensor([[2, 4, 1, 0], [5, 7, 0, 0]], dtype=torch.long)
    lengths = torch.tensor([3, 2], dtype=torch.long)

    candidate_mask = torch.zeros((2, 4, 10), dtype=torch.bool)
    candidate_mask[0, 0, [2, 3]] = True
    candidate_mask[0, 1, [4, 5]] = True
    # (0, 2) reste tout False -> repli neutre anti-NaN testé en backward
    candidate_mask[1, 0, [5, 6]] = True
    candidate_mask[1, 1, [7, 8]] = True
    candidate_mask[:, 2:, :] = True  # padding

    logits = model(input_ids, candidate_mask, lengths=lengths)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    loss = criterion(logits.view(-1, 10), target_ids.view(-1))

    assert torch.isfinite(loss), f"Loss non finie : {loss.item()}"
    loss.backward()

    has_grad = False
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            has_grad = True
            assert torch.isfinite(param.grad).all(), f"Gradient non fini pour {name}"
    assert has_grad


def test_bilstm_filtered_compatible_with_predict_sentence(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    checkpoints_dir = tmp_path / "checkpoints"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    vocab_words = {
        "token2id": {"<PAD>": 0, "<UNK>": 1, "ذهب": 2, "الطالب": 3},
        "id2token": {"0": "<PAD>", "1": "<UNK>", "2": "ذهب", "3": "الطالب"},
    }
    vocab_lemmas = {
        "token2id": {"<PAD>": 0, "<UNK>": 1, "ذَهَبَ": 2, "ذِهَاب": 3, "طَالِب": 4},
        "id2token": {"0": "<PAD>", "1": "<UNK>", "2": "ذَهَبَ", "3": "ذِهَاب", "4": "طَالِب"},
    }
    lmor = {"ذهب": [2, 3], "الطالب": [4]}

    (artifacts_dir / "vocab_words.json").write_text(
        json.dumps(vocab_words, ensure_ascii=False), encoding="utf-8"
    )
    (artifacts_dir / "vocab_lemmas.json").write_text(
        json.dumps(vocab_lemmas, ensure_ascii=False), encoding="utf-8"
    )
    (artifacts_dir / "lmor.json").write_text(
        json.dumps(lmor, ensure_ascii=False), encoding="utf-8"
    )

    model = BiLSTMFiltered(
        vocab_words_size=4,
        vocab_lemmas_size=5,
        embed_dim=16,
        hidden_dim=8,
        dropout=0.1,
        padding_idx=0,
    )
    ckpt_path = checkpoints_dir / "bilstm_filtered.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

    cfg = ProjectConfig(
        model=ModelConfig(embed_dim=16, hidden_dim=8, dropout=0.1, bidirectional=True),
        training=TrainingConfig(device="cpu"),
        data=DataConfig(),
        paths=PathsConfig(
            raw_dir=tmp_path / "data" / "raw",
            processed_dir=tmp_path / "data" / "processed",
            artifacts_dir=artifacts_dir,
            checkpoints_dir=checkpoints_dir,
            reports_dir=tmp_path / "reports",
        ),
        project_root=tmp_path,
    )

    preds = predict_sentence("ذهب الطالب", cfg=cfg, checkpoint_path=ckpt_path)
    assert len(preds) == 2
    assert preds[0][0] == "ذهب"
    assert preds[0][1] in {"ذَهَبَ", "ذِهَاب"}
    assert 0.0 < preds[0][2] <= 1.0
    assert preds[1][0] == "الطالب"
    assert preds[1][1] == "طَالِب"
    assert abs(preds[1][2] - 1.0) < 1e-5


def test_train_and_evaluate_end_to_end(tmp_path: Path) -> None:
    paths = PathsConfig(
        raw_dir=tmp_path / "data" / "raw",
        processed_dir=tmp_path / "data" / "processed",
        artifacts_dir=tmp_path / "artifacts",
        checkpoints_dir=tmp_path / "checkpoints",
        reports_dir=tmp_path / "reports",
    )
    paths.ensure_dirs()

    vocab_words = {
        "token2id": {"<PAD>": 0, "<UNK>": 1, "ذهب": 2, "الطالب": 3, "الولد": 4},
        "id2token": {"0": "<PAD>", "1": "<UNK>", "2": "ذهب", "3": "الطالب", "4": "الولد"},
    }
    vocab_lemmas = {
        "token2id": {"<PAD>": 0, "<UNK>": 1, "ذَهَبَ": 2, "ذِهَاب": 3, "طَالِب": 4, "وَلَد": 5},
        "id2token": {
            "0": "<PAD>",
            "1": "<UNK>",
            "2": "ذَهَبَ",
            "3": "ذِهَاب",
            "4": "طَالِب",
            "5": "وَلَد",
        },
    }
    lmor = {"ذهب": [2, 3], "الطالب": [4], "الولد": [5]}

    (paths.artifacts_dir / "vocab_words.json").write_text(
        json.dumps(vocab_words, ensure_ascii=False), encoding="utf-8"
    )
    (paths.artifacts_dir / "vocab_lemmas.json").write_text(
        json.dumps(vocab_lemmas, ensure_ascii=False), encoding="utf-8"
    )
    (paths.artifacts_dir / "lmor.json").write_text(
        json.dumps(lmor, ensure_ascii=False), encoding="utf-8"
    )

    train_records = [
        {"tokens_norm": ["ذهب", "الطالب"], "lemmas": ["ذَهَبَ", "طَالِب"]},
        {"tokens_norm": ["ذهب", "الولد"], "lemmas": ["ذِهَاب", "وَلَد"]},
    ]
    ext_records = [
        {"tokens_norm": ["ذهب", "كلمة_غير_معروفة"], "lemmas": ["ذَهَبَ", "خَارِج"]},
    ]
    for split in ("train.jsonl", "dev.jsonl", "test.jsonl"):
        (paths.processed_dir / split).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in train_records) + "\n",
            encoding="utf-8",
        )
    (paths.processed_dir / "external_test.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ext_records) + "\n",
        encoding="utf-8",
    )

    cfg = ProjectConfig(
        model=ModelConfig(embed_dim=16, hidden_dim=8, dropout=0.1, bidirectional=True),
        training=TrainingConfig(
            batch_size=2, epochs=2, lr=0.01, grad_clip=1.0, seed=42, device="cpu"
        ),
        data=DataConfig(max_seq_len=8),
        paths=paths,
        project_root=tmp_path,
    )

    train_summary = train(cfg)
    ckpt_path = Path(train_summary["checkpoint_path"])
    assert ckpt_path.is_file()

    eval_summary = evaluate_all(cfg)
    report_path = paths.reports_dir / "eval_summary.json"
    assert report_path.is_file()

    assert eval_summary["dataset_a_test"]["total_tokens"] == 4
    assert eval_summary["dataset_a_test"]["ambiguous_tokens"] == 2
    assert eval_summary["dataset_a_test"]["fallback_rate"] == 0.0
    assert eval_summary["dataset_a_test"]["tokens_per_sec"] > 0.0

    assert eval_summary["dataset_b_external_test"]["total_tokens"] == 2
    assert eval_summary["dataset_b_external_test"]["fallback_tokens"] == 1
    assert eval_summary["dataset_b_external_test"]["fallback_rate"] == 50.0


def test_predict_detailed_and_error_inspection(tmp_path: Path) -> None:
    paths = PathsConfig(
        raw_dir=tmp_path / "data" / "raw",
        processed_dir=tmp_path / "data" / "processed",
        artifacts_dir=tmp_path / "artifacts",
        checkpoints_dir=tmp_path / "checkpoints",
        reports_dir=tmp_path / "reports",
    )
    paths.ensure_dirs()

    vocab_words = {
        "token2id": {"<PAD>": 0, "<UNK>": 1, "ذهب": 2, "الطالب": 3},
        "id2token": {"0": "<PAD>", "1": "<UNK>", "2": "ذهب", "3": "الطالب"},
    }
    vocab_lemmas = {
        "token2id": {"<PAD>": 0, "<UNK>": 1, "ذَهَبَ": 2, "ذِهَاب": 3, "طَالِب": 4},
        "id2token": {"0": "<PAD>", "1": "<UNK>", "2": "ذَهَبَ", "3": "ذِهَاب", "4": "طَالِب"},
    }
    lmor = {"ذهب": [2, 3], "الطالب": [4]}

    (paths.artifacts_dir / "vocab_words.json").write_text(
        json.dumps(vocab_words, ensure_ascii=False), encoding="utf-8"
    )
    (paths.artifacts_dir / "vocab_lemmas.json").write_text(
        json.dumps(vocab_lemmas, ensure_ascii=False), encoding="utf-8"
    )
    (paths.artifacts_dir / "lmor.json").write_text(
        json.dumps(lmor, ensure_ascii=False), encoding="utf-8"
    )

    model = BiLSTMFiltered(
        vocab_words_size=4,
        vocab_lemmas_size=5,
        embed_dim=16,
        hidden_dim=8,
        dropout=0.0,
        padding_idx=0,
    )
    ckpt_path = paths.checkpoints_dir / "bilstm_filtered.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

    cfg = ProjectConfig(
        model=ModelConfig(embed_dim=16, hidden_dim=8, dropout=0.0, bidirectional=True),
        training=TrainingConfig(device="cpu"),
        data=DataConfig(max_seq_len=8),
        paths=paths,
        project_root=tmp_path,
    )

    details = predict_sentence_detailed("ذهب الطالب كلمة_غريبة", cfg=cfg, checkpoint_path=ckpt_path)
    assert len(details) == 3
    assert details[0]["is_ambiguous"] is True and details[0]["is_fallback"] is False
    assert details[1]["is_ambiguous"] is False and details[1]["status"] == "Unique (L_mor)"
    assert details[2]["is_fallback"] is True and details[2]["status"] == "OOV (repli)"

    # Split avec écart de vocalisation ("طالب" sans tashkeel vs "طَالِب") et OOV
    (paths.processed_dir / "diag.jsonl").write_text(
        json.dumps(
            {"tokens_norm": ["الطالب", "كلمة_غريبة"], "lemmas": ["طالب", "خَارِج"]},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    report = inspect_split_errors("diag.jsonl", cfg, limit_errors=2, checkpoint_path=ckpt_path)
    assert report["inspected_sentences"] == 1
    assert len(report["errors"]) == 2
    assert report["tashkeel_only_errors"] == 1
    assert report["oov_fallback_errors"] == 1

