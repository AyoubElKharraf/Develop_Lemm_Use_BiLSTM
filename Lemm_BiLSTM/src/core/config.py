"""Chargement validé de config.yaml, création des dossiers et reproductibilité.

Liaison projet :
  - Point d'entrée de configuration consommé par tous les scripts (`preprocess`,
    `vocab_lexicon`, `dataset`, `train`, `evaluate`, `predict`, `app.py`).
  - Garantit les contrats partagés : `embed_dim=128`, `hidden_dim=128`, `PAD=0`, `UNK=1`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

try:
    import numpy as np
except ImportError:  # pragma: no cover - dépendance optionnelle avant venv
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover - dépendance optionnelle avant venv
    torch = None  # type: ignore[assignment]


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@dataclass
class ModelConfig:
    """Hyperparamètres de l'architecture BiLSTM filtrée."""

    embed_dim: int = 128
    hidden_dim: int = 128
    dropout: float = 0.3
    bidirectional: bool = True


@dataclass
class TrainingConfig:
    """Paramètres d'entraînement et de reproductibilité."""

    batch_size: int = 32
    epochs: int = 10
    lr: float = 0.001
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "cuda"


@dataclass
class DataConfig:
    """Paramètres des séquences et des tokens spéciaux."""

    max_seq_len: int = 57
    pad_token: str = "<PAD>"
    unk_token: str = "<UNK>"
    pad_lemma: str = "<PAD>"
    unk_lemma: str = "<UNK>"
    pad_token_id: int = 0
    unk_token_id: int = 1
    pad_lemma_id: int = 0
    unk_lemma_id: int = 1


@dataclass
class PathsConfig:
    """Chemins de travail du projet (résolus depuis la racine Lemm_BiLSTM)."""

    raw_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data/raw")
    processed_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data/processed")
    artifacts_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "artifacts")
    checkpoints_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "checkpoints")
    reports_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "reports")

    def ensure_dirs(self) -> None:
        """Crée automatiquement tous les répertoires de travail s'ils n'existent pas."""
        for directory in (
            self.raw_dir,
            self.processed_dir,
            self.artifacts_dir,
            self.checkpoints_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass
class MorphologyConfig:
    """Options d'analyseur morphologique externe au runtime (désactivé par défaut)."""

    use_external_analyzer: bool = False
    analyzer_mode: str = "camel"
    cache_path: Path = field(default_factory=lambda: PROJECT_ROOT / "artifacts/morph_cache.json")
    camel_db_name: str = "calima-msa-r13"


@dataclass
class ProjectConfig:
    """Configuration complète du projet."""

    model: ModelConfig
    training: TrainingConfig
    data: DataConfig
    paths: PathsConfig
    morphology: MorphologyConfig = field(default_factory=MorphologyConfig)
    project_root: Path = PROJECT_ROOT


def resolve_device(requested_device: str = "cuda") -> str:
    """Retourne 'cuda' si demandé et disponible, sinon bascule automatiquement sur 'cpu'."""
    if requested_device.startswith("cuda") and torch is not None and torch.cuda.is_available():
        return requested_device
    return "cpu"


def set_seed(seed: int) -> None:
    """Fixe les graines aléatoires pour Python, NumPy et PyTorch."""
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _resolve_path(raw_value: str | Path, base_dir: Path) -> Path:
    path = Path(raw_value)
    return path if path.is_absolute() else (base_dir / path).resolve()


def _validate_config(cfg: ProjectConfig) -> None:
    if cfg.model.embed_dim <= 0 or cfg.model.hidden_dim <= 0:
        raise ValueError("embed_dim et hidden_dim doivent être strictement positifs.")
    if not 0.0 <= cfg.model.dropout < 1.0:
        raise ValueError("dropout doit être dans [0.0, 1.0).")
    if cfg.training.batch_size <= 0 or cfg.training.epochs <= 0 or cfg.training.lr <= 0:
        raise ValueError("batch_size, epochs et lr doivent être strictement positifs.")
    if cfg.data.pad_token_id != 0 or cfg.data.pad_lemma_id != 0:
        raise ValueError("pad_token_id et pad_lemma_id doivent valoir 0.")
    if cfg.data.unk_token_id != 1 or cfg.data.unk_lemma_id != 1:
        raise ValueError("unk_token_id et unk_lemma_id doivent valoir 1.")


def load_config(
    config_path: str | Path | None = None,
    *,
    create_dirs: bool = True,
    apply_seed: bool = True,
) -> ProjectConfig:
    """Charge config.yaml, valide les valeurs, crée les dossiers et fixe la seed."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Fichier de configuration introuvable : {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw_data: dict[str, Any] = yaml.safe_load(handle) or {}

    base_dir = path.resolve().parent
    model_raw = raw_data.get("model", {})
    training_raw = raw_data.get("training", {})
    data_raw = raw_data.get("data", {})
    paths_raw = raw_data.get("paths", {})
    morph_raw = raw_data.get("morphology", {})

    model_cfg = ModelConfig(
        embed_dim=int(model_raw.get("embed_dim", 128)),
        hidden_dim=int(model_raw.get("hidden_dim", 128)),
        dropout=float(model_raw.get("dropout", 0.3)),
        bidirectional=bool(model_raw.get("bidirectional", True)),
    )

    requested_device = str(training_raw.get("device", "cuda"))
    training_cfg = TrainingConfig(
        batch_size=int(training_raw.get("batch_size", 32)),
        epochs=int(training_raw.get("epochs", 10)),
        lr=float(training_raw.get("lr", 0.001)),
        grad_clip=float(training_raw.get("grad_clip", 1.0)),
        seed=int(training_raw.get("seed", 42)),
        device=resolve_device(requested_device),
    )

    data_cfg = DataConfig(
        max_seq_len=int(data_raw.get("max_seq_len", 57)),
        pad_token=str(data_raw.get("pad_token", "<PAD>")),
        unk_token=str(data_raw.get("unk_token", "<UNK>")),
        pad_lemma=str(data_raw.get("pad_lemma", "<PAD>")),
        unk_lemma=str(data_raw.get("unk_lemma", "<UNK>")),
        pad_token_id=int(data_raw.get("pad_token_id", 0)),
        unk_token_id=int(data_raw.get("unk_token_id", 1)),
        pad_lemma_id=int(data_raw.get("pad_lemma_id", 0)),
        unk_lemma_id=int(data_raw.get("unk_lemma_id", 1)),
    )

    paths_cfg = PathsConfig(
        raw_dir=_resolve_path(paths_raw.get("raw_dir", "data/raw"), base_dir),
        processed_dir=_resolve_path(paths_raw.get("processed_dir", "data/processed"), base_dir),
        artifacts_dir=_resolve_path(paths_raw.get("artifacts_dir", "artifacts"), base_dir),
        checkpoints_dir=_resolve_path(paths_raw.get("checkpoints_dir", "checkpoints"), base_dir),
        reports_dir=_resolve_path(paths_raw.get("reports_dir", "reports"), base_dir),
    )

    morph_cfg = MorphologyConfig(
        use_external_analyzer=bool(morph_raw.get("use_external_analyzer", False)),
        analyzer_mode=str(morph_raw.get("analyzer_mode", "camel")),
        cache_path=_resolve_path(
            morph_raw.get("cache_path", "artifacts/morph_cache.json"), base_dir
        ),
        camel_db_name=str(morph_raw.get("camel_db_name", "calima-msa-r13")),
    )

    cfg = ProjectConfig(
        model=model_cfg,
        training=training_cfg,
        data=data_cfg,
        paths=paths_cfg,
        morphology=morph_cfg,
        project_root=base_dir,
    )
    _validate_config(cfg)

    if create_dirs:
        cfg.paths.ensure_dirs()
    if apply_seed:
        set_seed(cfg.training.seed)

    return cfg
