from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel
from sklearn.decomposition import PCA

from firppc.density import compute_ilds
from firppc.weights import compute_composite_weight, compute_drw, apply_weight_cap

from data_pipeline.loader import load_processed_dataset


router = APIRouter()


class ComputeWeightsRequest(BaseModel):
    alpha: float
    efl_values: list[float]
    severity_values: list[float]
    dataset: str


@router.post("/compute-weights")
def compute_weights(req: ComputeWeightsRequest) -> dict[str, Any]:
    alpha = float(req.alpha)
    efl_values = np.asarray(req.efl_values, dtype=float)
    severity_values = np.asarray(req.severity_values, dtype=float)
    if efl_values.shape != severity_values.shape:
        raise ValueError("efl_values and severity_values must have the same length")

    # Compute ILDS on a 500-point subsample from the dataset.
    processed = load_processed_dataset(req.dataset)
    X = processed["X"]
    labels_gt = processed["labels"]
    rare_group_ids = processed["rare_group_ids"]

    n_sub = min(500, X.shape[0])
    # Deterministic subsample (avoid randomness for UI stability).
    # Frontend can assume the returned ordering matches `X_sub[:n_sub]`.
    X_sub = X[:n_sub]
    ilds_norm = compute_ilds(X_sub)

    # If the request arrays are shorter/longer than subsample, adapt by slicing.
    m = min(len(efl_values), ilds_norm.shape[0])
    efl_values = efl_values[:m]
    severity_values = severity_values[:m]
    ilds_norm = ilds_norm[:m]

    drw_norm = compute_drw(X_sub[:m], efl=efl_values, severity=severity_values)
    W = compute_composite_weight(ilds_norm, drw_norm, alpha=alpha)
    W_capped = apply_weight_cap(W)

    # 2D projection for visualization.
    pca_2d = PCA(n_components=2, random_state=42)
    X_2d = pca_2d.fit_transform(X_sub[:m]).astype(float)

    is_rare = np.isin(labels_gt[:m], rare_group_ids).tolist()

    return {
        "weights": W_capped.tolist(),
        "ilds": ilds_norm.tolist(),
        "drw": drw_norm.tolist(),
        "alpha_used": alpha,
        "X_2d": X_2d.tolist(),
        "isRare": is_rare,
    }

