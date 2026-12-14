"""Tests unitaires Lot 1 : normalisation arabe, filtrage MWT CoNLL-U et non-fuite de L_mor."""

from __future__ import annotations

import json
from pathlib import Path

from src.core.arabic_utils import (
    generate_clitic_candidates,
    normalize_arabic,
    remove_tashkeel,
    tokenize_for_inference,
)
from src.core.config import DataConfig, ModelConfig, PathsConfig, ProjectConfig, TrainingConfig
from src.data_pipeline.dataset import (
    LemmaDataset,
    pad_collate_fn,
    resolve_lmor_candidates,
    resolve_word_id,
)
from src.data_pipeline.preprocess import parse_conllu_file
from src.morphology.morph_analyzer import BaseMorphAnalyzer, RuntimeMorphResolver
from src.morphology.vocab_lexicon import build_vocabularies_and_lmor


def test_remove_tashkeel_and_tatweel() -> None:
    assert remove_tashkeel("ذَهَـبَ الطَّالِبُ") == "ذهب الطالب"
    assert remove_tashkeel("كِتَابٌ") == "كتاب"
    assert remove_tashkeel("") == ""


def test_normalize_arabic_unifies_alifs() -> None:
    assert normalize_arabic("أَإِآٱلْـمَدْرَسَةُ") == "اااالمدرسة"
    assert normalize_arabic("  إِلَى  ") == "الى"
    assert normalize_arabic("") == ""


def test_parse_conllu_filters_mwt_and_keeps_vocalized_lemmas(tmp_path: Path) -> None:
    conllu_content = (
        "# sent_id = test1\n"
        "# text = بالمدرسة\n"
        "1-2\tبالمدرسة\t_\t_\t_\t_\t_\t_\t_\t_\n"
        "1\tب\tبِ\tADP\tP---------\t_\t2\tcase\t_\t_\n"
        "2\tالمدرسة\tمَدرَسَة\tNOUN\tN------S2D\t_\t0\troot\t_\t_\n"
        "3\tأحمد\tأَحمَد\tNOUN\tN------S1I\t_\t2\tnmod\t_\t_\n"
        "\n"
    )
    conllu_file = tmp_path / "sample.conllu"
    conllu_file.write_text(conllu_content, encoding="utf-8")

    records = parse_conllu_file(conllu_file)
    assert len(records) == 1
    assert records[0]["tokens_norm"] == ["ب", "المدرسة", "احمد"]
    assert records[0]["lemmas"] == ["بِ", "مَدرَسَة", "أَحمَد"]


def test_vocab_and_lmor_no_data_leakage(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    processed_dir = tmp_path / "data" / "processed"
    artifacts_dir = tmp_path / "artifacts"
    checkpoints_dir = tmp_path / "checkpoints"
    reports_dir = tmp_path / "reports"

    paths = PathsConfig(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        artifacts_dir=artifacts_dir,
        checkpoints_dir=checkpoints_dir,
        reports_dir=reports_dir,
    )
    paths.ensure_dirs()

    cfg = ProjectConfig(
        model=ModelConfig(),
        training=TrainingConfig(device="cpu"),
        data=DataConfig(),
        paths=paths,
        project_root=tmp_path,
    )

    train_records = [
        {"tokens_norm": ["ذهب", "الطالب"], "lemmas": ["ذَهَبَ", "طَالِب"]},
        {"tokens_norm": ["ذهب", "الولد"], "lemmas": ["ذِهَاب", "وَلَد"]},
    ]
    test_records = [
        {"tokens_norm": ["كلمة_اختبار_فقط"], "lemmas": ["لَمَّة_اخْتِبَار"]},
    ]
    external_records = [
        {"tokens_norm": ["كلمة_خارجية_فقط"], "lemmas": ["لَمَّة_خَارِجِيَّة"]},
    ]

    (processed_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_records) + "\n",
        encoding="utf-8",
    )
    (processed_dir / "test.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in test_records) + "\n",
        encoding="utf-8",
    )
    (processed_dir / "external_test.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in external_records) + "\n",
        encoding="utf-8",
    )

    out_paths = build_vocabularies_and_lmor(cfg)

    vocab_words = json.loads(out_paths["vocab_words"].read_text(encoding="utf-8"))
    vocab_lemmas = json.loads(out_paths["vocab_lemmas"].read_text(encoding="utf-8"))
    lmor = json.loads(out_paths["lmor"].read_text(encoding="utf-8"))

    assert vocab_words["token2id"]["<PAD>"] == 0
    assert vocab_words["token2id"]["<UNK>"] == 1
    assert vocab_lemmas["token2id"]["<PAD>"] == 0
    assert vocab_lemmas["token2id"]["<UNK>"] == 1

    # Aucune fuite depuis test.jsonl ou external_test.jsonl
    assert "كلمة_اختبار_فقط" not in vocab_words["token2id"]
    assert "كلمة_خارجية_فقط" not in vocab_words["token2id"]
    assert "لَمَّة_اخْتِبَار" not in vocab_lemmas["token2id"]
    assert "لَمَّة_خَارِجِيَّة" not in vocab_lemmas["token2id"]
    assert "كلمة_اختبار_فقط" not in lmor
    assert "كلمة_خارجية_فقط" not in lmor

    # Le mot ambigu "ذهب" doit contenir exactement les 2 lemmes observés dans train
    assert "ذهب" in lmor
    expected_ids = sorted(
        [vocab_lemmas["token2id"]["ذَهَبَ"], vocab_lemmas["token2id"]["ذِهَاب"]]
    )
    assert lmor["ذهب"] == expected_ids


def test_lemma_dataset_mask_and_anti_nan_fallback(tmp_path: Path) -> None:
    vocab_words = {
        "token2id": {"<PAD>": 0, "<UNK>": 1, "ذهب": 2, "الطالب": 3},
        "id2token": {"0": "<PAD>", "1": "<UNK>", "2": "ذهب", "3": "الطالب"},
    }
    vocab_lemmas = {
        "token2id": {"<PAD>": 0, "<UNK>": 1, "ذَهَبَ": 2, "ذِهَاب": 3, "طَالِب": 4},
        "id2token": {"0": "<PAD>", "1": "<UNK>", "2": "ذَهَبَ", "3": "ذِهَاب", "4": "طَالِب"},
    }
    lmor = {"ذهب": [2, 3], "الطالب": [4]}

    jsonl_file = tmp_path / "sample.jsonl"
    jsonl_file.write_text(
        json.dumps({"tokens_norm": ["ذهب", "كلمة_غير_معروفة"], "lemmas": ["ذَهَبَ", "خَارِج"]}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )

    dataset = LemmaDataset(
        jsonl_path=jsonl_file,
        vocab_words=vocab_words,
        vocab_lemmas=vocab_lemmas,
        lmor=lmor,
        max_seq_len=4,
    )
    assert len(dataset) == 1
    sample = dataset[0]

    assert sample["word_ids"].tolist() == [2, 1, 0, 0]
    assert sample["lemma_ids"].tolist() == [2, 1, 0, 0]
    assert sample["seq_len"] == 2
    assert sample["fallback_count"] == 1

    mask = sample["candidate_mask"]
    assert mask.shape == (4, 5)
    # Position 0 ("ذهب") -> uniquement [2, 3] à True
    assert mask[0].tolist() == [False, False, True, True, False]
    # Position 1 (OOV) -> repli neutre anti-NaN (tout True)
    assert mask[1].all().item() is True
    # Positions 2, 3 (<PAD>) -> repli neutre anti-NaN (tout True)
    assert mask[2].all().item() is True
    assert mask[3].all().item() is True

    batch = pad_collate_fn([sample, sample])
    assert batch["word_ids"].shape == (2, 4)
    assert batch["candidate_mask"].shape == (2, 4, 5)
    assert batch["fallback_tokens"] == 2


def test_clitic_aware_resolution() -> None:
    cands = generate_clitic_candidates("فالمهندس")
    assert "المهندس" in cands
    assert "مهندس" in cands

    lmor = {"تدور": [2], "مهندس": [3], "طالب": [4]}
    word2id = {"<PAD>": 0, "<UNK>": 1, "تدور": 2, "مهندس": 3, "طالب": 4}

    ids_w, fb_w = resolve_lmor_candidates("وتدور", lmor, 5)
    assert ids_w == [2] and fb_w is False
    assert resolve_word_id("وتدور", word2id, 1) == 2

    ids_al, fb_al = resolve_lmor_candidates("الطالب", lmor, 5)
    assert ids_al == [4] and fb_al is False

    ids_oov, fb_oov = resolve_lmor_candidates("كلمة_غريبة", lmor, 5)
    assert ids_oov == [] and fb_oov is True


def test_tokenize_for_inference_and_enclitics() -> None:
    tokens = tokenize_for_inference("ذهب الطالب إلى المسجد. يوم، كيف؟")
    assert tokens == ["ذهب", "الطالب", "إلى", "المسجد", "يوم", "كيف"]

    cands = generate_clitic_candidates("كتابه")
    assert "كتاب" in cands
    cands_dual = generate_clitic_candidates("وكتابهما"[:6])  # وكتابه
    assert "كتاب" in cands_dual

    lmor = {"كتاب": [2], "بيت": [3]}
    ids_enc, fb_enc = resolve_lmor_candidates("بيتها", lmor, 5)
    assert ids_enc == [3] and fb_enc is False


def test_runtime_morph_resolver_filtering_caching_and_graceful_fallback(tmp_path: Path) -> None:
    class _MissingAnalyzer(BaseMorphAnalyzer):
        def get_candidate_lemmas(self, word_norm: str) -> list[str]:
            raise ImportError("camel-tools absent")

    class _MockAnalyzer(BaseMorphAnalyzer):
        def __init__(self) -> None:
            self.calls = 0

        def get_candidate_lemmas(self, word_norm: str) -> list[str]:
            self.calls += 1
            return ["قَرَأ", "لَمَّة_خَارِج_Vl"]

    lemma2id = {"<PAD>": 0, "<UNK>": 1, "قَرَأ": 2}
    lmor: dict[str, list[int]] = {}

    # 1. Repli gracieux si dépendance externe absente
    missing_resolver = RuntimeMorphResolver(lemma2id, external_analyzer=_MissingAnalyzer())
    ids_missing, fb_missing = resolve_lmor_candidates(
        "قرا", lmor, len(lemma2id), external_resolver=missing_resolver
    )
    assert ids_missing == [] and fb_missing is True

    # 2. Filtrage strict sur V_l + mise en cache locale
    cache_file = tmp_path / "morph_cache.json"
    mock = _MockAnalyzer()
    resolver = RuntimeMorphResolver(lemma2id, external_analyzer=mock, cache_path=cache_file)

    ids_ok, fb_ok = resolve_lmor_candidates(
        "قرا", lmor, len(lemma2id), external_resolver=resolver
    )
    assert ids_ok == [2] and fb_ok is False
    assert mock.calls == 1
    assert cache_file.is_file()

    # Rechargement depuis le cache sans réinterroger l'analyseur
    reloaded = RuntimeMorphResolver(lemma2id, external_analyzer=mock, cache_path=cache_file)
    assert reloaded.resolve("قرا") == [2]
    assert mock.calls == 1
