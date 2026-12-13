"""Acquisition et vérification des fichiers CoNLL-U de UD_Arabic-PADT."""

from __future__ import annotations

import shutil
from pathlib import Path

from src.core.config import ProjectConfig, load_config

PADT_FILES = {
    "train": "ar_padt-ud-train.conllu",
    "dev": "ar_padt-ud-dev.conllu",
    "test": "ar_padt-ud-test.conllu",
}

GITHUB_RAW_BASE = "https://raw.githubusercontent.com/UniversalDependencies/UD_Arabic-PADT/master"


def _download_file(url: str, dest_path: Path, timeout: int = 60) -> None:
    import requests

    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    dest_path.write_bytes(response.content)


def download_ud_padt(
    cfg: ProjectConfig | None = None,
    *,
    force: bool = False,
) -> dict[str, Path]:
    """Copie UD_Arabic-PADT depuis ../Dataset/UD_Arabic-PADT-master/ vers data/raw/ (ou télécharge)."""
    config = cfg or load_config()
    local_source_dir = config.project_root.parent / "Dataset" / "UD_Arabic-PADT-master"
    resolved_paths: dict[str, Path] = {}

    for split, filename in PADT_FILES.items():
        dest_path = config.paths.raw_dir / filename
        if dest_path.is_file() and dest_path.stat().st_size > 0 and not force:
            resolved_paths[split] = dest_path
            continue

        local_src = local_source_dir / filename
        if local_src.is_file() and local_src.stat().st_size > 0:
            shutil.copy2(local_src, dest_path)
            print(f"[download_data] Copié ({split}) : {local_src} -> {dest_path}")
        else:
            url = f"{GITHUB_RAW_BASE}/{filename}"
            print(f"[download_data] Téléchargement ({split}) : {url} -> {dest_path}")
            _download_file(url, dest_path)

        resolved_paths[split] = dest_path

    return resolved_paths


def main() -> None:
    paths = download_ud_padt()
    for split, path in paths.items():
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  - {split}: {path} ({size_mb:.2f} Mo)")


if __name__ == "__main__":
    main()
