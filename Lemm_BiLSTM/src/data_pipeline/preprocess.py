"""Prétraitement de UD_Arabic-PADT (Dataset A) et Nemlar / Alkhalil (Dataset B) vers JSONL.

Liaison projet :
  - Appelle `src/data_pipeline/download_data.py` et `src/core/arabic_utils.normalize_arabic`.
  - Produit `data/processed/{train,dev,test}.jsonl` (Dataset A) et
    `external_test.jsonl` / `external_test_alkhalil.jsonl` (Dataset B).
  - Ces fichiers JSONL sont ensuite lus par `vocab_lexicon.py` et `dataset.py`.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

import conllu

from src.core.arabic_utils import normalize_arabic
from src.core.config import ProjectConfig, load_config
from src.data_pipeline.download_data import PADT_FILES, download_ud_padt


def parse_conllu_file(conllu_path: str | Path) -> list[dict[str, list[str]]]:
    """Lit un fichier CoNLL-U en excluant les MWT (ex. 4-5) et normalise les formes."""
    path = Path(conllu_path)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier CoNLL-U introuvable : {path}")

    records: list[dict[str, list[str]]] = []
    with path.open("r", encoding="utf-8") as handle:
        for sentence in conllu.parse_incr(handle):
            tokens_norm: list[str] = []
            lemmas: list[str] = []

            for token in sentence:
                # Filtrage strict des intervalles multi-mots (ex. '4-5') et noeuds vides ('1.1')
                if not isinstance(token.get("id"), int):
                    continue

                form = str(token.get("form") or "").strip()
                lemma = str(token.get("lemma") or "").strip()
                tok_norm = normalize_arabic(form)

                if not tok_norm or not lemma or lemma == "_":
                    continue

                tokens_norm.append(tok_norm)
                lemmas.append(lemma)

            if tokens_norm:
                records.append({"tokens_norm": tokens_norm, "lemmas": lemmas})

    return records


def _iter_nemlar_xml_files(nemlar_dir: Path) -> list[Path]:
    nested = nemlar_dir / "Nemlar"
    search_dir = nested if nested.is_dir() else nemlar_dir
    return sorted(search_dir.glob("*.xml"))


def parse_nemlar_dir(
    nemlar_dir: str | Path,
    *,
    skip_non_arabic: bool = True,
) -> list[dict[str, list[str]]]:
    """Extrait les phrases annotées de NEMLAR (.xml) avec la même normalisation."""
    root_dir = Path(nemlar_dir)
    xml_files = _iter_nemlar_xml_files(root_dir)
    if not xml_files:
        raise FileNotFoundError(f"Aucun fichier XML NEMLAR trouvé dans : {root_dir}")

    records: list[dict[str, list[str]]] = []
    for xml_path in xml_files:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        for sentence_el in root.findall(".//sentence"):
            annotation_el = sentence_el.find("annotation")
            if annotation_el is None:
                continue

            tokens_norm: list[str] = []
            lemmas: list[str] = []

            for lex_el in annotation_el.findall("ArabicLexical"):
                word = (lex_el.attrib.get("word") or "").strip()
                lemma = (lex_el.attrib.get("lemma") or "").strip()
                pos = (lex_el.attrib.get("pos") or "").strip()

                if not word or not lemma or lemma == "+":
                    continue
                if skip_non_arabic and pos == "غير عربية":
                    continue

                tok_norm = normalize_arabic(word)
                if not tok_norm:
                    continue

                tokens_norm.append(tok_norm)
                lemmas.append(lemma)

            if tokens_norm:
                records.append({"tokens_norm": tokens_norm, "lemmas": lemmas})

    return records


def parse_alkhalil_parquet(parquet_path: str | Path) -> list[dict[str, list[str]]]:
    """Extrait les paires alignées (Sentence, Lemma) d'AlkhalilCorpusLemmas (.parquet)."""
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pandas et pyarrow sont requis pour lire AlkhalilCorpusLemmas (.parquet)."
        ) from exc

    path = Path(parquet_path)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier Parquet introuvable : {path}")

    df = pd.read_parquet(path, columns=["Sentence", "Lemma"])
    records: list[dict[str, list[str]]] = []

    for sentence_raw, lemma_raw in zip(df["Sentence"], df["Lemma"]):
        if not isinstance(sentence_raw, str) or not isinstance(lemma_raw, str):
            continue

        raw_words = sentence_raw.split()
        raw_lemmas = lemma_raw.split()
        if not raw_words or len(raw_words) != len(raw_lemmas):
            continue

        tokens_norm: list[str] = []
        lemmas: list[str] = []
        for word, lemma in zip(raw_words, raw_lemmas):
            tok_norm = normalize_arabic(word)
            lemma_clean = lemma.strip()
            if tok_norm and lemma_clean:
                tokens_norm.append(tok_norm)
                lemmas.append(lemma_clean)

        if tokens_norm:
            records.append({"tokens_norm": tokens_norm, "lemmas": lemmas})

    return records


def save_jsonl(records: Iterable[dict[str, list[str]]], output_path: str | Path) -> int:
    """Écrit les séquences au format JSONL (une phrase par ligne, sans ligne vide)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            if not record.get("tokens_norm") or not record.get("lemmas"):
                continue
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def preprocess_all(
    cfg: ProjectConfig | None = None,
    *,
    dataset_b: str = "nemlar",
    only_dataset_b: bool = False,
) -> dict[str, int]:
    """Exécute le prétraitement Dataset A (train/dev/test) et Dataset B (nemlar/alkhalil/both)."""
    config = cfg or load_config()
    counts: dict[str, int] = {}

    if not only_dataset_b:
        raw_paths = download_ud_padt(config)
        for split in PADT_FILES:
            records = parse_conllu_file(raw_paths[split])
            out_path = config.paths.processed_dir / f"{split}.jsonl"
            counts[split] = save_jsonl(records, out_path)
            n_tokens = sum(len(r["tokens_norm"]) for r in records)
            print(f"[preprocess] {split}: {counts[split]} phrases, {n_tokens} tokens -> {out_path}")

    dataset_b_choice = dataset_b.lower().strip()
    if dataset_b_choice == "none":
        return counts

    dataset_root = config.project_root.parent / "Dataset"
    targets: list[tuple[str, str, list[dict[str, list[str]]]]] = []

    if dataset_b_choice in ("nemlar", "both"):
        nemlar_records = parse_nemlar_dir(dataset_root / "Nemlar")
        targets.append(("external_test", "external_test.jsonl", nemlar_records))

    if dataset_b_choice == "alkhalil":
        parquet_path = dataset_root / "AlkhalilCorpusLemmas" / "data" / "train-00000-of-00001.parquet"
        alkhalil_records = parse_alkhalil_parquet(parquet_path)
        targets.append(("external_test_alkhalil", "external_test.jsonl", alkhalil_records))
    elif dataset_b_choice == "both":
        parquet_path = dataset_root / "AlkhalilCorpusLemmas" / "data" / "train-00000-of-00001.parquet"
        alkhalil_records = parse_alkhalil_parquet(parquet_path)
        targets.append(("external_test_alkhalil", "external_test_alkhalil.jsonl", alkhalil_records))
    elif dataset_b_choice != "nemlar":
        raise ValueError(
            f"Dataset B non supporté : {dataset_b}. Choisir nemlar, alkhalil, both ou none."
        )

    for key, filename, ext_records in targets:
        ext_path = config.paths.processed_dir / filename
        counts[key] = save_jsonl(ext_records, ext_path)
        ext_tokens = sum(len(r["tokens_norm"]) for r in ext_records)
        print(
            f"[preprocess] {key} ({filename}): "
            f"{counts[key]} phrases, {ext_tokens} tokens -> {ext_path}"
        )

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prétraitement Dataset A (PADT) & Dataset B")
    parser.add_argument(
        "--dataset-b",
        choices=["nemlar", "alkhalil", "both", "none"],
        default="nemlar",
        help="Corpus externe(s) à préparer (défaut: nemlar ; 'both' garde Nemlar + Alkhalil)",
    )
    parser.add_argument(
        "--only-dataset-b",
        action="store_true",
        help="Ne prétraite que le Dataset B sans régénérer train/dev/test.jsonl",
    )
    args = parser.parse_args()
    preprocess_all(dataset_b=args.dataset_b, only_dataset_b=args.only_dataset_b)


if __name__ == "__main__":
    main()
