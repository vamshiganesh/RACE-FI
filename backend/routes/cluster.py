from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel

from firppc.clustering import firppc


router = APIRouter()


class ClusterStepRequest(BaseModel):
    X_2d: list[list[float]]
    W: list[float]
    k: int
    step: int
    centroids: list[list[float]]


def _objective(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray, W: np.ndarray) -> float:
    chosen = centroids[labels]
    sq_err = np.sum((X - chosen) ** 2, axis=1)
    return float(np.sum(W * sq_err))


@router.post("/cluster-step")
def cluster_step(req: ClusterStepRequest) -> dict[str, Any]:
    X = np.asarray(req.X_2d, dtype=float)
    W = np.asarray(req.W, dtype=float)
    centroids = np.asarray(req.centroids, dtype=float)
    k = int(req.k)

    if centroids.shape != (k, X.shape[1]):
        raise ValueError(f"centroids must have shape (k, d). Got {centroids.shape}, expected {(k, X.shape[1])}")

    # ONE Lloyd iteration: assignment -> weighted centroid update.
    dists_sq = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    labels = np.argmin(dists_sq, axis=1)

    centroids_new = centroids.copy()
    for j in range(k):
        idx = np.where(labels == j)[0]
        if idx.size == 0:
            continue
        wj = W[idx]
        wsum = float(np.sum(wj))
        if wsum <= 0:
            continue
        centroids_new[j] = np.sum(wj[:, None] * X[idx], axis=0) / wsum

    J = _objective(X, labels, centroids_new, W)
    movement = float(np.max(np.abs(centroids_new - centroids)))
    converged = movement < 1e-6

    return {
        "labels": labels.astype(int).tolist(),
        "centroids": centroids_new.tolist(),
        "J": J,
        "converged": bool(converged),
    }

