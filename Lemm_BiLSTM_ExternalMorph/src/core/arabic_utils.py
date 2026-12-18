"""Utilitaires de normalisation linguistique pour l'arabe.

Liaison projet :
  - Utilisé par `src/data_pipeline/preprocess.py` et `src/morphology/vocab_lexicon.py`
    pour normaliser les formes d'entrée (`tokens_norm`) tout en préservant les lemmes vocalisés.
  - Utilisé par `src/data_pipeline/dataset.py`, `src/engine/predict.py` et `app.py`
    pour la tokenisation en inférence et la résolution sans proclitiques/enclitiques.
"""

import re

# Diacritiques arabes (harakat, tanwin, shadda, sukun, alif khanjariya) et tatweel
_TASHKEEL_AND_TATWEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")

# Variantes d'Alif à unifier vers Alif nu (ا)
_ALIF_TRANSLATION = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
    }
)


def remove_tashkeel(text: str) -> str:
    """Supprime les diacritiques arabes (tashkeel) et le tatweel (ـ)."""
    if not text:
        return ""
    return _TASHKEEL_AND_TATWEEL_RE.sub("", text)


def normalize_arabic(text: str) -> str:
    """Normalise un texte arabe : supprime le tashkeel/tatweel et unifie les Alifs."""
    if not text:
        return ""
    cleaned = remove_tashkeel(text)
    cleaned = cleaned.translate(_ALIF_TRANSLATION)
    return cleaned.strip()


# Ponctuation à détacher en inférence (CLI / Streamlit) pour éviter de faux OOV
_PUNCT_STRIP_CHARS = ".,،؟!;:«»\"'()[]{}"
# Proclitiques (conjonctions/prépositions) et enclitiques pronominaux testés en repli L_mor
_PROCLITIC_CHARS = {"و", "ف", "ب", "ل", "ك", "س"}
_ENCLITIC_SUFFIXES = ("ها", "هم", "هن", "كم", "نا", "ه", "ك")


def tokenize_for_inference(text: str) -> list[str]:
    """Découpe une phrase en mots en séparant/retirant la ponctuation arabe et latine."""
    tokens: list[str] = []
    for raw_tok in text.strip().split():
        cleaned = raw_tok.strip(_PUNCT_STRIP_CHARS)
        if cleaned:
            tokens.append(cleaned)
    return tokens


def generate_clitic_candidates(word_norm: str) -> list[str]:
    """Génère des variantes sans proclitiques/enclitiques courants pour le repli L_mor."""
    if not word_norm:
        return []

    candidates: list[str] = [word_norm]
    seen: set[str] = {word_norm}

    def _add(cand: str) -> None:
        if len(cand) >= 2 and cand not in seen:
            seen.add(cand)
            candidates.append(cand)

    # Proclitique simple suivi de ال (ex. فالمهندس -> المهندس puis مهندس)
    if len(word_norm) >= 5 and word_norm[0] in {"و", "ف", "ب", "ك", "ل"} and word_norm[1:3] == "ال":
        _add(word_norm[1:])
        _add(word_norm[3:])

    # Contraction لل (ex. للمدرسة -> المدرسة puis مدرسة)
    if len(word_norm) >= 4 and word_norm.startswith("لل"):
        _add("ال" + word_norm[2:])
        _add(word_norm[2:])

    # Proclitique simple (ex. وتدور -> تدور, بالعراق -> العراق)
    if len(word_norm) >= 3 and word_norm[0] in _PROCLITIC_CHARS:
        _add(word_norm[1:])

    # Article défini ال (ex. الطالب -> طالب)
    if len(word_norm) >= 4 and word_norm.startswith("ال"):
        _add(word_norm[2:])

    # Enclitiques pronominaux courants (ex. كتابه -> كتاب, بيتها -> بيت)
    for base in list(candidates):
        for suffix in _ENCLITIC_SUFFIXES:
            if base.endswith(suffix) and len(base) - len(suffix) >= 2:
                _add(base[: -len(suffix)])

    return candidates
