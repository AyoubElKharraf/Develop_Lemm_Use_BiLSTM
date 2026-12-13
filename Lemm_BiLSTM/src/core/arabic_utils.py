"""Utilitaires de normalisation linguistique pour l'arabe."""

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
