from __future__ import annotations

import os
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi


def download_kaggle_dataset(dataset_slug: str, dest_dir: str, files: list[str] | None = None) -> None:
    """
    Download a Kaggle dataset (best-effort helper).

    Requires Kaggle credentials to be configured in environment or via .env.
    """

    Path(dest_dir).mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()

    # KaggleApi.dataset_download_files will place files under dest_dir.
    api.dataset_download_files(
        dataset_slug,
        path=dest_dir,
        unzip=True,
        quiet=False,
        files=files,
    )


def ensure_data_directories() -> None:
    for p in ["data/raw", "data/processed", "data/raw/ieee-cis", "data/raw/paysim"]:
        Path(p).mkdir(parents=True, exist_ok=True)

