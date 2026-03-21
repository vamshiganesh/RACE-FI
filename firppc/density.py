from __future__ import annotations

import numpy as np
from sklearn.neighbors import KernelDensity


def _silverman_bandwidth_per_feature(X: np.ndarray) -> float:
    """
    Silverman's rule applied per feature then averaged into a single scalar h.
    """

    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array of shape (n, d)")
    n, d = X.shape
    if n <= 1:
        return 1.0

    # h = 1.06 * std * n^(-1/5), applied per feature.
    stds = np.std(X, axis=0, ddof=1)
    # Avoid zero bandwidth if a feature is constant.
    stds = np.where(stds <= 0, 1e-12, stds)
    h_per_feature = 1.06 * stds * (n ** (-1.0 / 5.0))
    return float(np.mean(h_per_feature))


def compute_kde_balltree(X: np.ndarray, bandwidth: float | None = None) -> np.ndarray:
    """
    Compute KDE density estimate for each point in X using Ball Tree.

    If bandwidth is None, use Silverman's rule: h = 1.06 * std * n^(-1/5)
    applied per feature, then averaged.

    Returns:
        rho (n,) array of density values
    """

    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array of shape (n, d)")
    n = X.shape[0]
    if n == 0:
        return np.array([], dtype=float)

    h = float(bandwidth) if bandwidth is not None else _silverman_bandwidth_per_feature(X)
    h = max(h, 1e-12)

    kde = KernelDensity(kernel="gaussian", bandwidth=h, algorithm="ball_tree")
    kde.fit(X)
    # score_samples returns log density.
    log_rho = kde.score_samples(X)
    rho = np.exp(log_rho)
    return rho


def compute_ilds(X: np.ndarray, bandwidth: float | None = None, epsilon: float = 1e-10) -> np.ndarray:
    """
    Compute Inverse Local Density Score (ILDS):
        ILDS(x_i) = 1 / (rho(x_i) + epsilon)

    Returns:
        ILDS_norm (n,) array min-max normalized to [0, 1]
    """

    rho = compute_kde_balltree(X, bandwidth=bandwidth)
    ilds = 1.0 / (rho + epsilon)

    # Min-max normalization to [0, 1]
    lo = float(np.min(ilds)) if ilds.size else 0.0
    hi = float(np.max(ilds)) if ilds.size else 0.0
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo <= 0:
        return np.zeros_like(ilds, dtype=float)
    return (ilds - lo) / (hi - lo)

