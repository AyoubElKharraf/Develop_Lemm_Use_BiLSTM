"""Package data_pipeline : acquisition, prétraitement CoNLL-U/Dataset B et Dataset PyTorch."""

from .dataset import (
    ArabicLemmaDataset,
    LemmaDataset,
    build_candidate_mask,
    pad_collate_fn,
    resolve_lmor_candidates,
    resolve_word_id,
)
from .download_data import PADT_FILES, download_ud_padt
from .preprocess import (
    parse_alkhalil_parquet,
    parse_conllu_file,
    parse_nemlar_dir,
    preprocess_all,
    save_jsonl,
)

__all__ = [
    "PADT_FILES",
    "download_ud_padt",
    "parse_conllu_file",
    "parse_nemlar_dir",
    "parse_alkhalil_parquet",
    "save_jsonl",
    "preprocess_all",
    "LemmaDataset",
    "ArabicLemmaDataset",
    "build_candidate_mask",
    "pad_collate_fn",
    "resolve_lmor_candidates",
    "resolve_word_id",
]
