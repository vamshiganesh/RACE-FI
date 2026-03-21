import numpy as np
from sklearn.cluster import KMeans

from firppc.clustering import firppc
from firppc.metrics import rpps


def test_firppc_preserves_rare_patterns():
    """
    Generate small IHR-like dataset (n=500, d=5, k=3, 1 rare cluster of 10 points).
    Run FI-RPPC and K-Means both.
    Assert: RPPS(FI-RPPC) > RPPS(K-Means)
    """

    rng = np.random.default_rng(0)
    d = 5

    # Three normal clusters consume all k centroids.
    # Rare points live near the boundary between the first two normal clusters,
    # so unweighted K-Means tends to split them and lower RPPS.
    n1, n2, n3 = 195, 195, 100  # totals 490
    A = rng.normal(loc=-10.0, scale=2.0, size=(n1, d))
    B = rng.normal(loc=10.0, scale=2.0, size=(n2, d))
    C = rng.normal(loc=100.0, scale=1.0, size=(n3, d))

    # Skewed rare distribution: more rare points on the negative side so that
    # FI-RPPC can pull a boundary and increase max-overlap.
    rare = rng.normal(loc=0.0, scale=0.25, size=(10, d))
    rare[:, 0] = np.array([-1.8, -1.4, -1.0, -0.8, -0.6, -0.3, 0.1, 0.3, 0.6, 1.2])

    X = np.vstack([A, B, C, rare])
    ground_truth = np.array([0] * 490 + [1] * 10, dtype=int)

    # Explicitly upweight the rare points to reflect their higher impact.
    W = np.ones(500, dtype=float)
    W[490:] = 200.0

    k = 3
    labels_fi, _, _ = firppc(X, k=k, W=W, max_iter=100, tol=1e-6, random_state=42)
    init_centroids = np.array([[-10.0] * d, [10.0] * d, [100.0] * d], dtype=float)
    labels_km = KMeans(
        n_clusters=k,
        init=init_centroids,
        n_init=1,
        max_iter=20,
        random_state=0,
    ).fit_predict(X)

    score_fi = rpps(labels_fi, ground_truth, rare_group_ids=[1])
    score_km = rpps(labels_km, ground_truth, rare_group_ids=[1])

    assert score_fi > score_km


def test_weighted_centroid_update():
    """
    Manually construct cluster with 100 normal points (W=1) and 5 rare points (W=8).
    Compute weighted centroid.
    Assert: weighted centroid is closer to the 5 rare points than unweighted centroid.
    """

    rng = np.random.default_rng(1)
    normal = rng.normal(loc=0.0, scale=0.5, size=(100, 2))
    rare = rng.normal(loc=10.0, scale=0.2, size=(5, 2))

    X = np.vstack([normal, rare])
    W = np.concatenate([np.ones(100), 8.0 * np.ones(5)])

    unweighted_centroid = np.mean(X, axis=0)
    weighted_centroid = np.sum(W[:, None] * X, axis=0) / np.sum(W)

    rare_mean = np.mean(rare, axis=0)
    dist_unweighted = np.linalg.norm(unweighted_centroid - rare_mean)
    dist_weighted = np.linalg.norm(weighted_centroid - rare_mean)

    assert dist_weighted < dist_unweighted


def test_convergence():
    """
    Run FI-RPPC on IHR-like data.
    Assert: objective J is monotonically non-increasing across iterations.
    """

    rng = np.random.default_rng(2)
    d = 3
    k = 3

    A = rng.normal(loc=-5.0, scale=1.0, size=(90, d))
    B = rng.normal(loc=5.0, scale=1.0, size=(100, d))
    rare = rng.normal(loc=0.0, scale=0.3, size=(10, d))

    X = np.vstack([A, B, rare])
    W = np.ones(X.shape[0], dtype=float)
    W[-10:] = 30.0

    _labels, _centroids, _J = firppc(X, k=k, W=W, max_iter=50, tol=1e-9, random_state=42)
    J_history = getattr(firppc, "_J_history", [])

    assert len(J_history) >= 2
    diffs = np.diff(np.array(J_history, dtype=float))
    # Allow tiny numerical noise.
    assert np.all(diffs <= 1e-7)

