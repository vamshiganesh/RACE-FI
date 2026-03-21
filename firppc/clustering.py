from __future__ import annotations

import numpy as np


def _kmeans_plusplus_init(X: np.ndarray, k: int, random_state: int) -> np.ndarray:
    """
    Manual k-means++ seeding (D^2) with deterministic RNG.
    """

    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if k <= 0 or k > n:
        raise ValueError("k must satisfy 1 <= k <= n")

    rng = np.random.default_rng(random_state)

    centroids = np.empty((k, X.shape[1]), dtype=float)
    first = int(rng.integers(0, n))
    centroids[0] = X[first]

    # Distances to closest centroid (squared).
    closest_dist_sq = np.sum((X - centroids[0]) ** 2, axis=1)

    for i in range(1, k):
        dist_sq_sum = float(np.sum(closest_dist_sq))
        if dist_sq_sum <= 0:
            # All points are identical; just duplicate remaining centroids.
            centroids[i] = X[int(rng.integers(0, n))]
            continue

        probs = closest_dist_sq / dist_sq_sum
        idx = int(rng.choice(n, p=probs))
        centroids[i] = X[idx]
        new_dist_sq = np.sum((X - centroids[i]) ** 2, axis=1)
        closest_dist_sq = np.minimum(closest_dist_sq, new_dist_sq)

    return centroids


def firppc(
    X: np.ndarray,
    k: int,
    W: np.ndarray,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    FI-RPPC: Risk-weighted K-Means.

    Weighted centroid update:
        mu_j = sum(W_i * x_i for x_i in C_j) / sum(W_i for x_i in C_j)

    Objective:
        J = sum over all j: sum over x_i in C_j: W_i * ||x_i - mu_j||^2

    Convergence: stop when |J_prev - J_curr| < tol OR max_iter reached.

    Returns:
        labels (n,) cluster assignments
        centroids (k, d) final centroids
        J_final float final objective value
    """

    X = np.asarray(X, dtype=float)
    W = np.asarray(W, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2D")
    n, d = X.shape
    if W.shape != (n,):
        raise ValueError("W must be shape (n,)")

    if k <= 0 or k > n:
        raise ValueError("k must satisfy 1 <= k <= n")

    centroids = _kmeans_plusplus_init(X, k=k, random_state=random_state)
    labels = np.zeros(n, dtype=int)

    J_history: list[float] = []

    # Weighted k-means: each iteration decreases (or keeps) the weighted objective.
    J_prev: float | None = None

    for _it in range(int(max_iter)):
        # Assignment step.
        # Compute squared distances to each centroid.
        # Shape: (n, k)
        dists_sq = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists_sq, axis=1)

        # Update centroids with weighted mean.
        centroids_new = centroids.copy()
        for j in range(k):
            idx = np.where(labels == j)[0]
            if idx.size == 0:
                # Keep centroid to preserve determinism; objective should not jump.
                continue
            wj = W[idx]
            wsum = float(np.sum(wj))
            if wsum <= 0:
                continue
            centroids_new[j] = np.sum(wj[:, None] * X[idx], axis=0) / wsum

        centroids = centroids_new

        # Objective computation.
        # J = sum_i W_i * ||x_i - mu_{label_i}||^2
        chosen_centroids = centroids[labels]
        sq_err = np.sum((X - chosen_centroids) ** 2, axis=1)
        J_curr = float(np.sum(W * sq_err))
        J_history.append(J_curr)

        if J_prev is not None:
            if abs(J_prev - J_curr) < float(tol):
                break
        J_prev = J_curr

    # Expose history for tests/debugging without changing return signature.
    firppc._J_history = J_history  # type: ignore[attr-defined]

    return labels, centroids, float(J_history[-1] if J_history else 0.0)

