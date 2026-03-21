from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score

from .clustering import firppc


def select_alpha_spearman(ilds_norm: np.ndarray, drw_norm: np.ndarray) -> float:
    """
    Adaptive alpha selection via Spearman rank correlation.
    rho_s > 0.6  → alpha = 0.5
    0.3 <= rho_s <= 0.6 → alpha = 0.5 - (rho_s - 0.45) * 0.5
    rho_s < 0.3  → alpha = 0.3
    """

    ilds_norm = np.asarray(ilds_norm, dtype=float)
    drw_norm = np.asarray(drw_norm, dtype=float)
    if ilds_norm.shape != drw_norm.shape:
        raise ValueError("ilds_norm and drw_norm must have the same shape")

    rho_s = float(spearmanr(ilds_norm, drw_norm).correlation)
    if not np.isfinite(rho_s):
        rho_s = 0.0

    if rho_s > 0.6:
        return 0.5
    if rho_s < 0.3:
        return 0.3
    return float(0.5 - (rho_s - 0.45) * 0.5)


def select_alpha_silhouette(
    X: np.ndarray,
    W: np.ndarray,
    alpha_grid: list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    k: int = 7,
) -> float:
    """
    Secondary method:
        sweep alpha values, pick the one maximizing Silhouette score.

    Interpretation of W:
    - This function expects W to be either:
        (ilds_norm, drw_norm) stacked into shape (2, n), or
        a dict-like object with keys 'ilds_norm' and 'drw_norm'.
    """

    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    k_eff = min(int(k), max(2, n - 1))

    # Support the most likely call site shapes while keeping the required signature.
    if isinstance(W, dict):
        ilds_norm = np.asarray(W["ilds_norm"], dtype=float)
        drw_norm = np.asarray(W["drw_norm"], dtype=float)
    else:
        W = np.asarray(W, dtype=float)
        if W.ndim == 2 and W.shape[0] == 2 and W.shape[1] == n:
            ilds_norm = W[0]
            drw_norm = W[1]
        else:
            raise ValueError(
                "W must be either a dict with ilds_norm/drw_norm or a stacked (2, n) array."
            )

    best_alpha = float(alpha_grid[0])
    best_score = -np.inf

    for alpha in alpha_grid:
        w_alpha = alpha * ilds_norm + (1.0 - alpha) * drw_norm
        labels, _, _ = firppc(X, k_eff, w_alpha, max_iter=50, tol=1e-3, random_state=42)

        # Silhouette requires >=2 clusters.
        if len(np.unique(labels)) < 2:
            continue
        try:
            score = float(silhouette_score(X, labels))
        except Exception:
            continue

        if np.isfinite(score) and score > best_score:
            best_score = score
            best_alpha = float(alpha)

    return best_alpha

