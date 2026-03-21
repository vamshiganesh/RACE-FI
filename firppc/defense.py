from __future__ import annotations

import numpy as np
from scipy.stats import chi2


def mahalanobis_gate(X: np.ndarray, ilds: np.ndarray, percentile: float = 99.9) -> np.ndarray:
    """
    Flag points whose Mahalanobis distance from sample mean exceeds the
    percentile-th quantile of chi2(d) distribution.

    For flagged points: cap their ILDS at median ILDS.

    Returns:
        ilds_gated (n,) with capped values for noise candidates
    """

    X = np.asarray(X, dtype=float)
    ilds = np.asarray(ilds, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array")
    if ilds.ndim != 1 or ilds.shape[0] != X.shape[0]:
        raise ValueError("ilds must be shape (n,)")

    n, d = X.shape
    if n <= 1:
        return ilds.copy()

    mean = np.mean(X, axis=0)
    # Covariance matrix; add jitter for numerical stability.
    cov = np.cov(X, rowvar=False)
    if cov.shape != (d, d):
        cov = np.atleast_2d(cov)
    jitter = 1e-10
    cov = cov + jitter * np.eye(d, dtype=float)

    try:
        inv_cov = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        inv_cov = np.linalg.pinv(cov)

    centered = X - mean
    # Mahalanobis distance squared for each point.
    md2 = np.einsum("ni,ij,nj->n", centered, inv_cov, centered)

    threshold = float(chi2.ppf(percentile / 100.0, df=d))
    flagged = md2 > threshold

    ilds_gated = ilds.copy()
    if np.any(flagged):
        med = float(np.median(ilds))
        ilds_gated[flagged] = np.minimum(ilds_gated[flagged], med)
    return ilds_gated

