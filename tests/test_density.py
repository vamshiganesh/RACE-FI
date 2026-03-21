import numpy as np

from firppc.density import compute_kde_balltree, compute_ilds


def test_kde_balltree_shapes_and_positive():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    rho = compute_kde_balltree(X)
    assert rho.shape == (50,)
    assert np.all(rho > 0)


def test_ilds_normalized_to_unit_interval():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 2))
    ilds_norm = compute_ilds(X)
    assert ilds_norm.shape == (80,)
    assert np.min(ilds_norm) >= 0.0
    assert np.max(ilds_norm) <= 1.0

