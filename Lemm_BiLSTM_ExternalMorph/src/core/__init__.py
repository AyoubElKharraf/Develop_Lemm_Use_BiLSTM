"""Module core : configuration globale et normalisation du texte arabe."""

from .arabic_utils import (
    generate_clitic_candidates,
    normalize_arabic,
    remove_tashkeel,
    tokenize_for_inference,
)
from .config import (
    DataConfig,
    ModelConfig,
    MorphologyConfig,
    PathsConfig,
    ProjectConfig,
    TrainingConfig,
    load_config,
    resolve_device,
    set_seed,
)

__all__ = [
    "DataConfig",
    "ModelConfig",
    "MorphologyConfig",
    "PathsConfig",
    "ProjectConfig",
    "TrainingConfig",
    "load_config",
    "resolve_device",
    "set_seed",
    "remove_tashkeel",
    "normalize_arabic",
    "generate_clitic_candidates",
    "tokenize_for_inference",
]
