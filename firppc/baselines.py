from __future__ import annotations

import numpy as np

from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors

from .clustering import firppc


def run_kmeans(X, k, random_state=42) -> tuple[np.ndarray, np.ndarray]:
    model = KMeans(n_clusters=k, init="random", n_init=10, random_state=random_state)
    labels = model.fit_predict(X)
    return labels, model.cluster_centers_


def run_kmeanspp(X, k, random_state=42) -> tuple[np.ndarray, np.ndarray]:
    model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
    labels = model.fit_predict(X)
    return labels, model.cluster_centers_


def _k_distance_elbow_eps(X: np.ndarray, min_samples: int) -> float:
    n = X.shape[0]
    if min_samples >= n:
        min_samples = max(2, n - 1)

    nn = NearestNeighbors(n_neighbors=min_samples)
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    # k-distance: distance to the k-th neighbor.
    k_dist = np.sort(distances[:, -1])
    if k_dist.size < 3:
        return float(np.mean(k_dist)) if k_dist.size else 0.5
    # Simple elbow heuristic: find the point of maximum curvature proxy.
    diff1 = np.diff(k_dist)
    diff2 = np.diff(diff1)
    idx = int(np.argmax(diff2))
    idx = min(idx + 1, k_dist.size - 1)
    return float(k_dist[idx])


def run_dbscan(X, eps=None, min_samples=None) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    min_samples_eff = int(min_samples) if min_samples is not None else 5
    min_samples_eff = max(2, min(min_samples_eff, n - 1))

    if eps is None:
        eps = _k_distance_elbow_eps(X, min_samples_eff)
    eps = float(eps)

    model = DBSCAN(eps=eps, min_samples=min_samples_eff)
    return model.fit_predict(X)


def run_hdbscan(X, min_cluster_size=50) -> np.ndarray:
    try:
        import hdbscan  # type: ignore
    except ImportError as e:
        raise ImportError(
            "run_hdbscan requires the optional 'hdbscan' dependency. "
            "Install it or use run_dbscan instead."
        ) from e

    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
    return clusterer.fit_predict(X)


def run_uniform_kmeans(X, k, random_state=42) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    W = np.ones(n, dtype=float)
    labels, centroids, _ = firppc(X, k=k, W=W, random_state=random_state)
    return labels, centroids

