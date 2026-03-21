from __future__ import annotations

import os
from typing import Any

import numpy as np


def load_processed_dataset(dataset: str, processed_dir: str | None = None) -> dict[str, Any]:
    """
    Load a preprocessed dataset saved as NPZ.

    Expected files:
      data/processed/<dataset>.npz
    """

    if processed_dir is None:
        processed_dir = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
        processed_dir = os.path.abspath(processed_dir)

    npz_path = os.path.join(processed_dir, f"{dataset}.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Missing processed dataset: {npz_path}")

    with np.load(npz_path, allow_pickle=True) as f:
        data = {k: f[k] for k in f.files}

    # Normalize expected shapes/types.
    X = np.asarray(data["X"], dtype=float)
    labels = np.asarray(data["labels"])
    efl = np.asarray(data["efl"], dtype=float)
    severity = np.asarray(data["severity"], dtype=float)
    rare_group_ids = data["rare_group_ids"].tolist() if "rare_group_ids" in data else []

    return {"X": X, "labels": labels, "efl": efl, "severity": severity, "rare_group_ids": rare_group_ids}

