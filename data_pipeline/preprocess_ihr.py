from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def _ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def preprocess_ihr(
    output_path: str | None = None,
    n: int = 50_000,
    d: int = 10,
    random_state: int = 42,
) -> str:
    """
    Generate the synthetic IHR dataset matching the paper's Table I spec.

    Saves:
      data/processed/ihr.npz with keys: X, labels, efl, severity, rare_group_ids
    """

    rng = np.random.default_rng(random_state)

    if output_path is None:
        output_path = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "ihr.npz")
        output_path = os.path.abspath(output_path)

    _ensure_dir(os.path.dirname(output_path))

    # Spec counts sum to 49k; allocate the remainder to normal points to hit n=50k.
    # (This keeps the rare cluster sizes as specified.)
    n_normal_spec = 47_250
    n_fraud = 1_000
    n_failure = 500
    n_noise_spec = 250
    missing = n - (n_normal_spec + n_fraud + n_failure + n_noise_spec)
    if missing < 0:
        raise ValueError("Provided component counts exceed n.")

    n_normal = n_normal_spec + missing
    if n_normal % 5 != 0:
        # Ensure 5 equal normal clusters.
        # In practice with the spec numbers this should divide evenly after adding `missing`.
        n_normal = (n_normal // 5) * 5

    normal_per_cluster = n_normal // 5

    # Normal clusters: 5 multivariate Gaussians with moderate variance.
    normal_labels = np.empty((n_normal, 1), dtype=int)
    X_normal = np.empty((n_normal, d), dtype=float)

    # Spread centroids well apart along a single axis for separability.
    normal_centers = np.array([-12, -6, 0, 6, 12], dtype=float)
    cov_normal = np.eye(d, dtype=float) * 2.0  # moderate variance

    start = 0
    for cluster_id in range(5):
        size = normal_per_cluster
        end = start + size
        X_normal[start:end] = rng.multivariate_normal(mean=np.r_[normal_centers[cluster_id], np.zeros(d - 1)], cov=cov_normal, size=size)
        normal_labels[start:end, 0] = cluster_id
        start = end

    # Rare cluster 1 (Fraud): tight variance near periphery of normal distribution.
    fraud_label = 5
    cov_rare = np.eye(d, dtype=float) * 0.15  # tight
    fraud_center = np.r_[18.0, np.zeros(d - 1)]
    X_fraud = rng.multivariate_normal(mean=fraud_center, cov=cov_rare, size=n_fraud)
    labels_fraud = np.full((n_fraud, 1), fraud_label, dtype=int)

    # Rare cluster 2 (Failure): tight variance positioned similarly near periphery.
    failure_label = 6
    failure_center = np.r_[-18.0, np.zeros(d - 1)]
    X_failure = rng.multivariate_normal(mean=failure_center, cov=cov_rare, size=n_failure)
    labels_failure = np.full((n_failure, 1), failure_label, dtype=int)

    # Noise: uniform across feature space.
    noise_label = 7
    n_noise = n_noise_spec
    uniform_low, uniform_high = -25.0, 25.0
    X_noise = rng.uniform(low=uniform_low, high=uniform_high, size=(n_noise, d))
    labels_noise = np.full((n_noise, 1), noise_label, dtype=int)

    # In case of rounding/truncation, re-pack to exactly n by trimming.
    X = np.vstack([X_normal, X_fraud, X_failure, X_noise])
    labels = np.vstack([normal_labels, labels_fraud, labels_failure, labels_noise]).reshape(-1)

    if X.shape[0] < n:
        # Pad (should not happen with our construction, but keep it safe).
        pad = n - X.shape[0]
        X = np.vstack([X, rng.normal(size=(pad, d))])
        labels = np.concatenate([labels, rng.integers(0, 5, size=pad)])
    elif X.shape[0] > n:
        X = X[:n]
        labels = labels[:n]

    # EFL assignment.
    efl = np.empty((n,), dtype=float)
    severity = np.empty((n,), dtype=float)

    normal_mask = labels <= 4
    fraud_mask = labels == fraud_label
    failure_mask = labels == failure_label
    noise_mask = labels == noise_label

    efl[normal_mask] = rng.uniform(10.0, 500.0, size=int(np.sum(normal_mask)))
    efl[fraud_mask] = rng.uniform(5000.0, 50_000.0, size=int(np.sum(fraud_mask)))
    efl[failure_mask] = rng.uniform(2000.0, 20_000.0, size=int(np.sum(failure_mask)))
    efl[noise_mask] = rng.uniform(10.0, 500.0, size=int(np.sum(noise_mask)))

    severity[normal_mask] = 1.0
    severity[fraud_mask] = 10.0
    severity[failure_mask] = 5.0
    severity[noise_mask] = 1.0

    rare_group_ids = [fraud_label, failure_label]

    np.savez(
        output_path,
        X=X,
        labels=labels,
        efl=efl,
        severity=severity,
        rare_group_ids=np.array(rare_group_ids, dtype=int),
    )

    return output_path


if __name__ == "__main__":
    preprocess_ihr()

