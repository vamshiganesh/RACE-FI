import numpy as np

from firppc.weights import (
    apply_weight_cap,
    compute_composite_weight,
    compute_auto_drw,
    compute_drw,
)


def test_drw_normalization_range():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    efl = rng.uniform(10, 500, size=(30,))
    severity = rng.choice([1.0, 2.5, 5.0, 10.0], size=(30,))
    drw_norm = compute_drw(X, efl=efl, severity=severity)
    assert drw_norm.shape == (30,)
    assert np.min(drw_norm) >= 0.0
    assert np.max(drw_norm) <= 1.0


def test_composite_weight_shapes_and_alpha_extremes():
    ilds_norm = np.array([0.0, 0.5, 1.0])
    drw_norm = np.array([1.0, 0.5, 0.0])

    w_alpha_1 = compute_composite_weight(ilds_norm, drw_norm, alpha=1.0)
    assert np.allclose(w_alpha_1, ilds_norm)

    w_alpha_0 = compute_composite_weight(ilds_norm, drw_norm, alpha=0.0)
    assert np.allclose(w_alpha_0, drw_norm)


def test_apply_weight_cap_reduces_outliers():
    W = np.array([1, 1, 1, 1, 2, 100], dtype=float)
    W_capped = apply_weight_cap(W)
    assert W_capped.shape == W.shape
    assert W_capped[-1] <= W[-1]
    assert np.max(W_capped) <= np.max(W)


def test_auto_drw_runs():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 3))
    drw_auto = compute_auto_drw(X, efl=None)
    assert drw_auto.shape == (60,)
    assert np.min(drw_auto) >= 0.0
    assert np.max(drw_auto) <= 1.0

