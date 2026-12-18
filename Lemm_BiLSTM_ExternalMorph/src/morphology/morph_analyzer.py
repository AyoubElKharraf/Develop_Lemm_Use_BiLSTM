"""Analyseurs morphologiques hors contexte pour construire le lexique L_mor."""

from __future__ import annotations

import atexit
import json
import re
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from src.core.arabic_utils import normalize_arabic, remove_tashkeel

_CAMEL_SENSE_SUFFIX_RE = re.compile(r"_\d+$")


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
        # CAMeL Tools suffixe souvent le champ 'lex' par '_1', '_2'... qu'on retire pour aligner avec V_l
        candidates = _dedupe_preserve_order(
            _CAMEL_SENSE_SUFFIX_RE.sub("", str(item.get("lex", "")))
            for item in analyses
            if item.get("lex")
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


class RuntimeMorphResolver:
    """Résolveur morphologique runtime avec cache local et filtrage strict sur V_l.

    N'accède jamais aux fichiers de test pour pré-remplir le lexique : il interroge
    uniquement à la volée un analyseur externe (si activé et disponible) pour les mots
    absents de ``lmor.json``, filtre les lemmes sur ``vocab_lemmas.json`` et met en cache
    les résultats localement.
    """

    def __init__(
        self,
        lemma2id: dict[str, int],
        *,
        external_analyzer: BaseMorphAnalyzer | None = None,
        cache_path: str | Path | None = None,
        enabled: bool = True,
    ) -> None:
        self.lemma2id = lemma2id
        self.external_analyzer = external_analyzer
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.enabled = enabled
        self._unavailable = False
        self._dirty_count = 0
        self._save_every = 500
        self._cache: dict[str, list[int]] = {}
        # Index hors-tashkeel de V_l pour aligner les lemmes CAMeL (ex. دَارَ -> دَار)
        self._norm_lemma_index: dict[str, list[int]] = defaultdict(list)
        for lem, idx in lemma2id.items():
            if idx > 1:
                self._norm_lemma_index[remove_tashkeel(lem)].append(idx)
        if self.cache_path is not None and self.cache_path.is_file():
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._cache = {
                        str(k): [int(cid) for cid in v if 0 <= int(cid) < len(lemma2id)]
                        for k, v in raw.items()
                        if isinstance(v, list)
                    }
            except (OSError, ValueError, TypeError):
                self._cache = {}
        atexit.register(self.flush_cache)

    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, ensure_ascii=False),
            encoding="utf-8",
        )
        self._dirty_count = 0

    def flush_cache(self) -> None:
        """Sauvegarde le cache sur disque s'il contient des ajouts non écrits."""
        if self._dirty_count > 0:
            self._save_cache()

    def resolve(self, word_norm: str) -> list[int]:
        """Retourne les IDs dans V_l proposés par l'analyseur externe (avec repli gracieux)."""
        if not self.enabled or self._unavailable or self.external_analyzer is None:
            return []

        norm = normalize_arabic(word_norm)
        if not norm:
            return []

        if norm in self._cache:
            return list(self._cache[norm])

        try:
            raw_lemmas = self.external_analyzer.get_candidate_lemmas(norm)
        except (ImportError, OSError, RuntimeError, LookupError):
            self._unavailable = True
            return []

        matched_ids: set[int] = set()
        for lem in raw_lemmas:
            if lem in self.lemma2id:
                matched_ids.add(self.lemma2id[lem])
            else:
                norm_lem = remove_tashkeel(lem)
                if norm_lem in self._norm_lemma_index:
                    matched_ids.update(self._norm_lemma_index[norm_lem])

        filtered_ids = sorted(matched_ids)
        self._cache[norm] = filtered_ids
        self._dirty_count += 1
        if self._dirty_count >= self._save_every or (
            self.cache_path is not None and not self.cache_path.exists()
        ):
            self._save_cache()
        return list(filtered_ids)


def build_runtime_resolver(
    cfg: object,
    lemma2id: dict[str, int],
) -> RuntimeMorphResolver | None:
    """Construit un RuntimeMorphResolver si cfg.morphology.use_external_analyzer est activé."""
    morph_cfg = getattr(cfg, "morphology", None)
    if morph_cfg is None or not getattr(morph_cfg, "use_external_analyzer", False):
        return None

    mode = str(getattr(morph_cfg, "analyzer_mode", "camel"))
    cache_path = getattr(morph_cfg, "cache_path", None)
    camel_db = str(getattr(morph_cfg, "camel_db_name", "calima-msa-r13"))

    analyzer = create_morph_analyzer(
        mode=mode,
        cache_path=cache_path if mode == "alkhalil_cache" else None,
        camel_db_name=camel_db,
    )
    return RuntimeMorphResolver(
        lemma2id=lemma2id,
        external_analyzer=analyzer,
        cache_path=cache_path,
        enabled=True,
    )
