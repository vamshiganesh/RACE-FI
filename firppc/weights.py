from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


def _minmax_norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x.astype(float)
    lo = float(np.min(x))
    hi = float(np.max(x))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo <= 0:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def compute_drw(X: np.ndarray, efl: np.ndarray, severity: np.ndarray) -> np.ndarray:
    """
    Domain-Specific Risk Weight (DRW):
        DRW(x_i) = log(1 + EFL(x_i)) * Severity(x_i)

    Returns:
        DRW_norm (n,) min-max normalized
    """

    _ = X  # not used in the formula, kept for interface consistency
    efl = np.asarray(efl, dtype=float)
    severity = np.asarray(severity, dtype=float)
    if efl.shape != severity.shape:
        raise ValueError("efl and severity must have the same shape")
    drw = np.log1p(efl) * severity
    return _minmax_norm(drw)


def compute_auto_drw(X: np.ndarray, efl: np.ndarray | None = None) -> np.ndarray:
    """
    Taxonomy-free fallback:
    substitutes Isolation Forest anomaly score for Severity.

    Uses sklearn IsolationForest with n_estimators=100.
    If efl is None, uses uniform EFL=1.0 for all points.

    Returns:
        DRW_auto_norm (n,) min-max normalized
    """

    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if efl is None:
        efl = np.ones(n, dtype=float)
    efl = np.asarray(efl, dtype=float)
    if efl.shape != (n,):
        raise ValueError("efl must be shape (n,)")

    iso = IsolationForest(n_estimators=100, random_state=42)
    iso.fit(X)

    # decision_function: higher => more normal; anomalies are lower.
    # Convert to a positive "anomaly severity" by flipping the sign.
    anomaly_severity = -iso.decision_function(X)
    drw = np.log1p(efl) * anomaly_severity
    return _minmax_norm(drw)


def compute_composite_weight(ilds_norm: np.ndarray, drw_norm: np.ndarray, alpha: float) -> np.ndarray:
    """
    Composite weight:
        W_i = alpha * ILDS_norm + (1 - alpha) * DRW_norm
    """

    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    ilds_norm = np.asarray(ilds_norm, dtype=float)
    drw_norm = np.asarray(drw_norm, dtype=float)
    if ilds_norm.shape != drw_norm.shape:
        raise ValueError("ilds_norm and drw_norm must have the same shape")
    return alpha * ilds_norm + (1.0 - alpha) * drw_norm


def apply_weight_cap(W: np.ndarray) -> np.ndarray:
    """
    Cap:
        W_max = Q3(W) + 3 * IQR(W)
    """

    W = np.asarray(W, dtype=float)
    if W.size == 0:
        return W.astype(float)

    q1 = float(np.percentile(W, 25))
    q3 = float(np.percentile(W, 75))
    iqr = q3 - q1
    w_max = q3 + 3.0 * iqr
    return np.minimum(W, w_max)

