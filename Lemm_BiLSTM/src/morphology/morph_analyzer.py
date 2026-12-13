"""Analyseurs morphologiques hors contexte pour construire le lexique L_mor."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from src.core.arabic_utils import normalize_arabic


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


class BaseMorphAnalyzer(ABC):
    """Interface commune pour tout analyseur morphologique hors contexte."""

    @staticmethod
    def normalize_word(word: str) -> str:
        """Normalise un mot de surface selon les règles du projet."""
        return normalize_arabic(word)

    @abstractmethod
    def get_candidate_lemmas(self, word_norm: str) -> list[str]:
        """Retourne la liste des lemmes vocalisés candidats pour un mot normalisé."""


class TrainCacheMorphAnalyzer(BaseMorphAnalyzer):
    """Analyseur basé sur les observations de train.jsonl et un cache JSON local."""

    def __init__(
        self,
        lexicon: dict[str, list[str]] | None = None,
        *,
        train_jsonl_path: str | Path | None = None,
        cache_path: str | Path | None = None,
    ) -> None:
        self._lexicon: dict[str, list[str]] = {}
        if lexicon:
            for word, lemmas in lexicon.items():
                norm = self.normalize_word(word)
                if norm:
                    self._lexicon[norm] = _dedupe_preserve_order(lemmas)

        if train_jsonl_path is not None:
            self.load_from_train_jsonl(train_jsonl_path)
        if cache_path is not None and Path(cache_path).is_file():
            self.load_cache(cache_path)

    def load_from_train_jsonl(self, train_jsonl_path: str | Path) -> None:
        """Enrichit le lexique uniquement à partir de train.jsonl (zéro fuite)."""
        path = Path(train_jsonl_path)
        if not path.is_file():
            raise FileNotFoundError(f"Fichier train.jsonl introuvable : {path}")

        merged: dict[str, set[str]] = defaultdict(set)
        for word, lemmas in self._lexicon.items():
            merged[word].update(lemmas)

        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                for tok, lem in zip(record.get("tokens_norm", []), record.get("lemmas", [])):
                    norm = self.normalize_word(tok)
                    lem_clean = str(lem).strip()
                    if norm and lem_clean:
                        merged[norm].add(lem_clean)

        self._lexicon = {word: sorted(lemmas) for word, lemmas in merged.items()}

    def load_cache(self, cache_path: str | Path) -> None:
        """Charge un cache JSON {mot_normalisé: [lemmes_vocalisés]}."""
        path = Path(cache_path)
        if not path.is_file():
            raise FileNotFoundError(f"Cache morphologique introuvable : {path}")

        with path.open("r", encoding="utf-8") as handle:
            raw_cache: dict[str, list[str]] = json.load(handle)

        for word, lemmas in raw_cache.items():
            norm = self.normalize_word(word)
            if not norm:
                continue
            existing = self._lexicon.get(norm, [])
            self._lexicon[norm] = _dedupe_preserve_order([*existing, *lemmas])

    def save_cache(self, cache_path: str | Path) -> None:
        """Sauvegarde le cache courant au format JSON UTF-8."""
        path = Path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self._lexicon, handle, ensure_ascii=False, indent=2)

    def get_candidate_lemmas(self, word_norm: str) -> list[str]:
        norm = self.normalize_word(word_norm)
        return list(self._lexicon.get(norm, []))


class AlKhalilCacheMorphAnalyzer(TrainCacheMorphAnalyzer):
    """Adaptateur prêt à l'emploi pour un cache JSON exporté d'AlKhalil Morpho Sys 2."""

    def __init__(
        self,
        alkhalil_cache_path: str | Path | None = None,
        *,
        train_jsonl_path: str | Path | None = None,
    ) -> None:
        super().__init__(train_jsonl_path=train_jsonl_path, cache_path=alkhalil_cache_path)


class CamelMorphAnalyzer(BaseMorphAnalyzer):
    """Adaptateur prêt à être branché sur CAMeL Tools (MorphologyDB + Analyzer)."""

    def __init__(
        self,
        db_name: str = "calima-msa-r13",
        *,
        fallback_analyzer: BaseMorphAnalyzer | None = None,
    ) -> None:
        self.db_name = db_name
        self.fallback_analyzer = fallback_analyzer
        self._analyzer = None

    def _ensure_loaded(self) -> None:
        if self._analyzer is not None:
            return
        try:
            from camel_tools.morphology.analyzer import Analyzer
            from camel_tools.morphology.database import MorphologyDB
        except ImportError as exc:
            raise ImportError(
                "CAMeL Tools n'est pas installé. Installez 'camel-tools' et téléchargez "
                f"la base '{self.db_name}' ou utilisez 'train_cache'."
            ) from exc

        db = MorphologyDB.builtin_db(self.db_name)
        self._analyzer = Analyzer(db)

    def get_candidate_lemmas(self, word_norm: str) -> list[str]:
        norm = self.normalize_word(word_norm)
        if not norm:
            return []

        self._ensure_loaded()
        assert self._analyzer is not None
        analyses = self._analyzer.analyze(norm)
        candidates = _dedupe_preserve_order(
            str(item.get("lex", "")) for item in analyses if item.get("lex")
        )
        if not candidates and self.fallback_analyzer is not None:
            return self.fallback_analyzer.get_candidate_lemmas(norm)
        return candidates


def create_morph_analyzer(
    mode: str = "train_cache",
    *,
    train_jsonl_path: str | Path | None = None,
    cache_path: str | Path | None = None,
    camel_db_name: str = "calima-msa-r13",
) -> BaseMorphAnalyzer:
    """Fabrique l'analyseur morphologique selon le mode choisi."""
    normalized_mode = mode.lower().strip()
    if normalized_mode == "train_cache":
        return TrainCacheMorphAnalyzer(
            train_jsonl_path=train_jsonl_path,
            cache_path=cache_path,
        )
    if normalized_mode == "alkhalil_cache":
        return AlKhalilCacheMorphAnalyzer(
            alkhalil_cache_path=cache_path,
            train_jsonl_path=train_jsonl_path,
        )
    if normalized_mode == "camel":
        fallback = (
            TrainCacheMorphAnalyzer(train_jsonl_path=train_jsonl_path, cache_path=cache_path)
            if train_jsonl_path or cache_path
            else None
        )
        return CamelMorphAnalyzer(db_name=camel_db_name, fallback_analyzer=fallback)

    raise ValueError(
        f"Mode d'analyseur inconnu : {mode}. Choisir 'train_cache', 'alkhalil_cache' ou 'camel'."
    )
