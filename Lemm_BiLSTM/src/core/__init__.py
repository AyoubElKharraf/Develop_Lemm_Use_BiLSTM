"""Module core : configuration globale et normalisation du texte arabe."""

from .arabic_utils import generate_clitic_candidates, normalize_arabic, remove_tashkeel
from .config import (
    DataConfig,
    ModelConfig,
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
    "PathsConfig",
    "ProjectConfig",
    "TrainingConfig",
    "load_config",
    "resolve_device",
    "set_seed",
    "remove_tashkeel",
    "normalize_arabic",
    "generate_clitic_candidates",
]
