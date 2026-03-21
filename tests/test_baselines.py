import numpy as np

from firppc.baselines import run_dbscan, run_kmeans, run_kmeanspp, run_uniform_kmeans


def test_kmeans_wrappers_shapes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    labels_km, centroids_km = run_kmeans(X, k=3)
    labels_kpp, centroids_kpp = run_kmeanspp(X, k=3)

    assert labels_km.shape == (200,)
    assert centroids_km.shape == (3, 4)
    assert labels_kpp.shape == (200,)
    assert centroids_kpp.shape == (3, 4)


def test_uniform_kmeans_matches_weighted_interface():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(150, 3))
    labels, centroids = run_uniform_kmeans(X, k=2)
    assert labels.shape == (150,)
    assert centroids.shape == (2, 3)


def test_dbscan_returns_labels():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(120, 2))
    labels = run_dbscan(X, eps=0.5, min_samples=5)
    assert labels.shape == (120,)

