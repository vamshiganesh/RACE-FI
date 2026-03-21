from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


def rpps(labels: np.ndarray, ground_truth: np.ndarray, rare_group_ids: list) -> float:
    """
    Rare Pattern Preservation Score (RPPS).

    For each rare group r in rare_group_ids:
        Find cluster C_j* with maximum overlap with GT_r
        Compute |{x_i in C_j* : x_i in GT_r}| / |GT_r|

    RPPS = mean over all r

    Returns:
        float in [0, 1]
    """

    labels = np.asarray(labels)
    ground_truth = np.asarray(ground_truth)
    if labels.shape != ground_truth.shape:
        raise ValueError("labels and ground_truth must have the same shape")

    rare_group_ids = list(rare_group_ids)
    if len(rare_group_ids) == 0:
        raise ValueError("rare_group_ids must be non-empty")

    per_group_scores: list[float] = []

    for r in rare_group_ids:
        gt_mask = ground_truth == r
        n_gt = int(np.sum(gt_mask))
        if n_gt == 0:
            continue

        gt_labels = labels[gt_mask]
        unique_clusters, counts = np.unique(gt_labels, return_counts=True)
        max_overlap = int(np.max(counts))
        per_group_scores.append(max_overlap / n_gt)

    if len(per_group_scores) == 0:
        raise ValueError("All rare groups were empty in ground_truth")
    return float(np.mean(per_group_scores))


def compute_all_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    ground_truth: np.ndarray,
    rare_group_ids: list,
) -> dict:
    """
    Returns dict with keys: nmi, rpps, ari, silhouette
    """

    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    ground_truth = np.asarray(ground_truth)

    nmi = float(normalized_mutual_info_score(ground_truth, labels))
    ari = float(adjusted_rand_score(ground_truth, labels))
    rpps_score = float(rpps(labels, ground_truth, rare_group_ids))

    # Silhouette requires at least 2 clusters.
    if len(np.unique(labels)) < 2:
        silhouette = 0.0
    else:
        try:
            silhouette = float(silhouette_score(X, labels))
        except Exception:
            silhouette = 0.0

    return {"nmi": nmi, "rpps": rpps_score, "ari": ari, "silhouette": silhouette}

